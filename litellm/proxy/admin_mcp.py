import json
import os
import re
import secrets
import ssl
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from urllib.parse import quote, unquote, urlsplit

from cachetools import TTLCache
from fastapi import FastAPI, HTTPException, Request
from fastapi.routing import APIRoute
from pydantic import JsonValue, TypeAdapter
from starlette.datastructures import Headers, QueryParams
from starlette.responses import JSONResponse
from starlette.routing import Mount
from starlette.types import Receive, Scope, Send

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
    hash_token,
)
from litellm.proxy.admin_mcp_connector_names import CONNECTOR_TOOL_ROUTES
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.management.roles.authorize import WITHOUT_ROLES_SCOPE_KEY
from litellm.proxy.middleware.admission_control_middleware import ADMISSION_LEASE_SCOPE_KEY
from litellm.proxy.route_metadata import RouteCategory, category_of

if TYPE_CHECKING:
    import httpx2
    from fastmcp import FastMCP
    from mcp.server.transport_security import TransportSecuritySettings
    from starlette.applications import Starlette


@dataclass(frozen=True, slots=True)
class Authorization:
    principal: str
    tools: frozenset[str]
    allow_snapshots: bool = False


class AdminError(Exception):
    def __init__(self, message: str, status: int = 403) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class Operation:
    name: str
    method: str
    path: str
    operation_id: str

    @property
    def read_only(self) -> bool:
        return self.method == "GET"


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
_SECRET: Final = re.compile(
    r"(?:^|_)(?:api_key|password|secret|token|authorization|headers|credentials|credential_values|env_vars|private_key|litellm_params)$",
    re.I,
)
_MCP_SECRET: Final = frozenset(
    {"auth_value", "static_headers", "env", "args", "command", "aws_secret_access_key", "health_check_error"}
)
_MCP_LOCATION: Final = ("url", "uri", "endpoint", "issuer", "spec_path", "skills_url")
_KEY_ID: Final = re.compile(r"[a-f0-9]{64}")
_ARGUMENTS: Final[TypeAdapter[Mapping[str, JsonValue]]] = TypeAdapter(Mapping[str, JsonValue])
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
    def eligible() -> Iterator[Operation]:
        for (method, path), route in routes.items():
            if not route.include_in_schema or method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
                continue
            if (
                category_of(route) == RouteCategory.MANAGEMENT
                or (route.openapi_extra or {}).get("x-litellm-admin-mcp") is True
            ):
                yield Operation(route.name, method, path, route.unique_id)

    generated: Final = tuple(eligible())
    counts: Final = Counter(op.name for op in generated)

    def named(op: Operation) -> Operation:
        if counts[op.name] == 1:
            return op
        return replace(op, name=re.sub(r"[^a-z0-9]+", "_", (op.method + op.path).lower()).strip("_")[:56])

    return MappingProxyType({op.name: op for op in map(named, generated)})


def select_hosted_tools(app: object, allowed: frozenset[str], *, writable: bool) -> Mapping[str, Operation]:
    routes: Final = dict(_admin_routes(app))
    operations: Final = _operations(routes)
    # A name the hosted server lists means that tool, so a connector name only adds its route when no hosted tool has it
    connector_named: Final = frozenset(
        route for name, route in CONNECTOR_TOOL_ROUTES.items() if name in allowed and name not in operations
    )
    marked: Final = frozenset(
        key for key, route in routes.items() if (route.openapi_extra or {}).get("x-litellm-admin-mcp") is True
    )
    default: Final = frozenset(CONNECTOR_TOOL_ROUTES.values()) | marked
    return MappingProxyType(
        {
            op.operation_id: op
            for op in operations.values()
            if (
                "*" in allowed
                or op.name in allowed
                or (op.method, op.path) in connector_named
                or (not allowed and (op.method, op.path) in default)
            )
            and (op.read_only or writable)
        }
    )


async def get_admin_mcp_permissions(
    auth: UserAPIKeyAuth,
    request: Request,
    tool: str | None = None,
    path: str | None = None,
    *,
    scoped: bool = False,
    org_admin: bool = False,
    connector_names: bool = True,
) -> AdminMCPPermissions:
    app: Final = _scope_app(request.scope)
    if isinstance(app, FastAPI):
        await load_lazy_features(app, _ADMIN_FEATURES)
    routes: Final = dict(_admin_routes(app))
    operations: Final = _operations(routes)
    # The hosted server lists its own names only: a connector name can match a hosted tool on another route
    aliases: Final = connector_names and QueryParams(request.url.query).get("mcp_names") != "native"
    connector: Final = tuple(
        Operation(name, method, path, routes[(method, path)].unique_id)
        for name, (method, path) in (CONNECTOR_TOOL_ROUTES.items() if aliases else ())
        if (method, path) in routes
    )
    usable: Final = tuple(
        operation
        for operation in dict.fromkeys((*operations.values(), *connector))
        if _admin_tool_visible(auth, request, operation.method, route := routes[(operation.method, operation.path)])
        and (not scoped or _role_can_use_tool(auth, request, operation.method, route, org_admin))
    )
    allowed: Final = tuple(dict.fromkeys(operation.name for operation in usable))
    if tool is None:
        return AdminMCPPermissions(tools=allowed)
    requested: Final = tuple(operation for operation in usable if operation.name == tool)
    if not requested:
        return AdminMCPPermissions(tools=allowed, action_allowed=False)
    if path is None:
        return AdminMCPPermissions(tools=allowed, action_allowed=True)
    decoded_path: Final = unquote(path)
    methods: Final = {operation.method for operation in requested}
    matched: Final = {
        verb: candidate
        for (verb, _), candidate in reversed(routes.items())
        if verb in methods and candidate.path_regex.fullmatch(decoded_path)
    }
    action_allowed: Final = any(
        matched.get(operation.method) is routes[(operation.method, operation.path)]
        and _admin_route_allowed(auth, request, operation.method, decoded_path)
        for operation in requested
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
            auth, request, tool, path, scoped=tool is None, org_admin=is_org_admin, connector_names=False
        )
        if tool is not None and permissions.action_allowed is not True:
            raise AdminError("This credential cannot access this operation.", 403)
        return Authorization(
            principal=f"{principal.principal_type.value}:{principal.subject}",
            tools=frozenset(permissions.tools),
            allow_snapshots=bool(stored and stored.user_role == "proxy_admin" and auth.user_role == "proxy_admin"),
        )
    except AdminError:
        raise
    except Exception as exc:  # noqa: BLE001  # the connector must not expose exceptions from auth backends
        status: Final = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        code: Final = {"401": 401, "403": 403}.get(str(status), 503)
        raise AdminError("Gateway could not authorize this request.", code) from None


def _create_http_app(
    factory: type["FastMCP"],
    app: FastAPI,
    client: "httpx2.AsyncClient",
    security: "TransportSecuritySettings",
    identity: ContextVar[Authorization],
    invoked: ContextVar[str],
    resource: ContextVar[str],
    caller: ContextVar[Request],
    verify: Callable[[str, str], Awaitable[None]],
) -> "Starlette":
    from fastmcp.server.providers.openapi import MCPType, RouteMap
    from mcp import types
    from mcp.server import Server

    allowed: Final = frozenset(n.strip() for n in os.getenv("LITELLM_ADMIN_TOOLS", "").split(",") if n.strip())
    read_only: Final = os.getenv("LITELLM_ADMIN_READ_ONLY", "false").strip().lower()
    if read_only not in {"true", "false", "0", "1"}:
        raise ValueError("LITELLM_ADMIN_READ_ONLY must be true or false")
    operations: Final = _operations(dict(_admin_routes(app)))
    selected: Final = select_hosted_tools(app, allowed, writable=read_only in {"false", "0"})
    provider: Final = factory.from_openapi(
        app.openapi(),
        client=client,
        forward_client_headers=False,
        allow_path_slashes=True,
        validate_output=False,
        mcp_names={key: item.name for key, item in selected.items()},
        route_maps=[RouteMap(mcp_type=MCPType.EXCLUDE)],
        route_map_fn=lambda route, _: (
            MCPType.TOOL
            if route.operation_id
            and (item := selected.get(route.operation_id))
            and (item.method, item.path) == (route.method, route.path)
            else MCPType.EXCLUDE
        ),
    )
    snapshots: Final = TTLCache[str, tuple[str, str, str, str, str]](maxsize=64, ttl=300)
    helpers: Final = (
        types.Tool(
            name="describe_admin_tool",
            input_schema={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        ),
        types.Tool(
            name="read_admin_result",
            input_schema={
                "type": "object",
                "properties": {"result_id": {"type": "string"}, "view": {"const": "full"}},
                "required": ["result_id"],
            },
        ),
    )

    async def visible() -> Mapping[str, types.Tool]:
        auth: Final = identity.get()
        return MappingProxyType(
            {
                tool.name: tool.to_mcp_tool(
                    outputSchema=None,
                    annotations=types.ToolAnnotations(
                        read_only_hint=operations[tool.name].read_only,
                        destructive_hint=not operations[tool.name].read_only,
                    ),
                )
                for tool in await provider.list_tools()
                if tool.name in auth.tools and tool.name in operations
            }
        )

    async def list_tools(_: object, params: types.PaginatedRequestParams | None) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[*(await visible()).values(), *helpers[: 2 if identity.get().allow_snapshots else 1]]
        )

    async def execute(name: str, args: Mapping[str, JsonValue]) -> str:
        auth: Final = identity.get()
        owner: Final = hash_token(caller.get().headers["authorization"])
        if name == "describe_admin_tool":
            return (await visible())[str(args["name"])].model_dump_json(by_alias=True, exclude_none=True)
        if name == "read_admin_result" and auth.allow_snapshots:
            saved_owner, subject, source, path, text = snapshots[str(args["result_id"])]
            if saved_owner != owner or subject != auth.principal or source not in auth.tools:
                raise AdminError("Access denied")
            await verify(source, path)
            return text
        if name not in auth.tools or name not in operations:
            raise AdminError("Access denied")
        tool: Final = await provider.get_tool(name)
        if tool is None:
            raise AdminError("Tool disabled")
        token: Final = invoked.set(name)
        try:
            result: Final = await tool.run(dict(_arguments(args)))
        finally:
            invoked.reset(token)
        concrete: Final = resource.get()
        await verify(name, concrete)
        value: Final = _JSON.validate_python(
            result.structured_content
            if result.structured_content is not None
            else [block.model_dump(mode="json") for block in result.content]
        )
        redact: Final = partial(_redacted, mcp=operations[name].path.startswith("/v1/mcp/"))
        output: Final = json.dumps(json.loads(json.dumps(value), object_hook=redact), default=_unheld).replace(
            caller.get().headers["authorization"].partition(" ")[2], "[redacted]"
        )
        view: Final = _SETTINGS.validate_python(args.get("response", {})).get(
            "view", os.getenv("LITELLM_ADMIN_RESPONSE_VIEW", "full")
        )
        compact: Final = view == "compact" and auth.allow_snapshots and operations[name].read_only
        if compact and 16000 < len(output) <= 2_000_000 and "sk-" not in output:
            handle: Final = ssl.RAND_bytes(24).hex()
            snapshots[handle] = (owner, auth.principal, name, concrete, output)
            return json.dumps({"result_id": handle, "full_read": {"result_id": handle, "view": "full"}})
        return output

    async def call_tool(_: object, params: types.CallToolRequestParams) -> types.CallToolResult:
        try:
            answer: Final = await execute(params.name, _ARGUMENTS.validate_python(params.arguments or {}))
            return types.CallToolResult(content=[types.TextContent(type="text", text=answer)])
        except Exception:  # noqa: BLE001  # provider errors may contain secrets
            return types.CallToolResult(
                is_error=True,
                content=[
                    types.TextContent(type="text", text="Management call failed. Check state before retrying writes.")
                ],
            )

    server: Final = Server("litellm-admin-mcp", on_list_tools=list_tools, on_call_tool=call_tool)
    return server.streamable_http_app(
        stateless_http=True, json_response=True, max_request_body_size=256_000, transport_security=security
    )


def _arguments(args: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    wrappers: Final = tuple(args.get(key, {}) for key in ("path", "query", "body"))
    if not args.keys() <= {"path", "body", "query", "response"} or not all(isinstance(item, dict) for item in wrappers):
        return args
    return MappingProxyType(
        {
            **_ARGUMENTS.validate_python(args.get("path", {})),
            **_ARGUMENTS.validate_python(args.get("query", {})),
            **_ARGUMENTS.validate_python(args.get("body", {})),
        }
    )


def _has_embedded_secret(name: str, item: object) -> bool:
    return isinstance(item, str) and name.endswith(_MCP_LOCATION) and any(mark in item for mark in "@?#")


def _is_number(item: object) -> bool:
    return isinstance(item, (int, float)) and not isinstance(item, bool)


@dataclass(frozen=True, slots=True)
class _Held:
    definition: JsonValue


def _unheld(_: object) -> str:
    return "[redacted]"


def _redacted(fields: Mapping[str, "JsonValue | _Held"], mcp: bool = False) -> Mapping[str, "JsonValue | _Held"]:
    def safe(key: str, item: "JsonValue | _Held") -> "JsonValue | _Held":
        name: Final = key.lower()
        if name == "litellm_params":
            try:
                params: Final = json.loads(item, object_hook=_redacted) if isinstance(item, str) else item
            except ValueError:
                return "[redacted]"
            if not isinstance(params, dict):
                return "[redacted]"
            return {field: params[field] for field in ("model", "litellm_credential_name") if field in params}
        if mcp and (name in _MCP_SECRET or _has_embedded_secret(name, item)):
            return _Held(item) if isinstance(item, dict) else "[redacted]"
        if not _SECRET.search(key) or item is None or _is_number(item):
            return item
        if name in {"api_key", "token"} and isinstance(item, str) and _KEY_ID.fullmatch(item):
            return item
        return "[redacted]"

    safe_fields: Final = {key: safe(key, item) for key, item in fields.items()}
    properties: Final = safe_fields.get("properties")
    kind: Final = fields.get("type", "object")
    if "object" not in (kind if isinstance(kind, list) else [kind]) or not isinstance(properties, dict):
        return safe_fields
    shown: Final = {key: item.definition if isinstance(item, _Held) else item for key, item in properties.items()}
    return {**safe_fields, "properties": shown}


def _profile(response: "httpx2.Response", tool: str | None) -> Authorization:
    if response.status_code != 200:
        raise AdminError("Access denied", 401 if response.status_code == 401 else 403)
    data: Final = _SETTINGS.validate_json(response.content)
    user: Final = _SETTINGS.validate_python(data.get("user_info") or {})
    subject: Final = user.get("user_id")
    if not isinstance(subject, str) or not subject or subject != data.get("user_id"):
        raise AdminError("Access denied")
    if user.get("blocked") or user.get("deleted") or user.get("is_active") is False:
        raise AdminError("Access denied")
    permissions: Final = AdminMCPPermissions.model_validate(data.get("admin_mcp_permissions") or {"tools": ()})
    if tool and not permissions.action_allowed:
        raise AdminError("Access denied")
    return Authorization(subject, frozenset(permissions.tools), user.get("user_role") == "proxy_admin")


def _transport_security() -> "TransportSecuritySettings":
    from mcp.server.transport_security import TransportSecuritySettings

    configured_url: Final = os.environ.get("LITELLM_MCP_PUBLIC_URL") or os.environ.get("PROXY_BASE_URL", "")
    public_url: Final = urlsplit(configured_url)
    loopback: Final = public_url.hostname in ("localhost", "127.0.0.1", "::1")
    scheme: Final = "https" if loopback and public_url.scheme == "http" else public_url.scheme
    invalid: Final = scheme != "https" or not public_url.hostname or public_url.username
    if configured_url and invalid:
        raise ValueError("Expected an HTTPS gateway origin")
    origin: Final = f"{public_url.scheme}://{public_url.netloc}"
    return TransportSecuritySettings(
        allowed_hosts=["localhost:*", "127.0.0.1:*", "[::1]:*", *([public_url.netloc] if configured_url else [])],
        allowed_origins=[
            "http://localhost:*",
            "http://127.0.0.1:*",
            "http://[::1]:*",
            *([origin] if configured_url else []),
        ],
    )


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
        from fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "Admin MCP requires Python 3.12+ and the admin-mcp dependency group. "
            "Use a LiteLLM image that bundles it, or run uv sync --extra proxy --group admin-mcp."
        ) from exc

    security: Final = _transport_security()
    caller: Final[ContextVar[Request]] = ContextVar("admin_mcp_caller")
    identity: Final[ContextVar[Authorization]] = ContextVar("admin_mcp_identity")
    invoked: Final[ContextVar[str]] = ContextVar("admin_mcp_operation", default="")
    resource: Final[ContextVar[str]] = ContextVar("admin_mcp_resource")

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
        if invoked.get():
            path: Final = quote(Request(scope).url.path, safe="/")
            await verify(invoked.get(), path)
            resource.set(path)
        bearer: Final = request.headers["authorization"].encode("ascii")
        api_headers: Final = tuple(
            pair for pair in generated_headers.raw if pair[0] in {b"content-type", b"content-length", b"accept"}
        )
        configured_auth: Final = (
            ((configured_header, bearer),) if configured_header and configured_header != b"authorization" else ()
        )
        audit: Final = (
            ((b"litellm-changed-by", identity.get().principal.encode()),)
            if invoked.get() and identity.get().allow_snapshots
            else ()
        )
        headers: Final = list(
            caller_headers + api_headers + configured_auth + audit + ((b"authorization", bearer), (b"cookie", b""))
        )
        gateway_scope: Final[Scope] = {
            **scope,
            "client": request.client,
            "scheme": request.url.scheme,
            "headers": headers,
            ADMISSION_LEASE_SCOPE_KEY: request.scope.get(ADMISSION_LEASE_SCOPE_KEY),
            WITHOUT_ROLES_SCOPE_KEY: True,
            "state": dict(request.scope.get("state", {})),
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

    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=management_api), base_url="http://localhost"
    ) as client:
        from litellm.proxy import proxy_server
        from litellm.proxy.auth.user_api_key_auth import is_no_auth_dev_mode
        from litellm.proxy.mcp_server.bridge_token_flow import custom_auth_configured

        async def authorize(tool: str | None = None, path: str | None = None) -> Authorization:
            credential: Final = caller.get().headers["authorization"].partition(" ")[2]
            settings: Final = _gateway_settings()
            master: Final = proxy_server.master_key
            if not (
                (master and secrets.compare_digest(master.encode(), credential.encode()))
                or is_no_auth_dev_mode(master, settings)
                or custom_auth_configured()
                or settings.get("enable_oauth2_auth")
                or settings.get("enable_oauth2_proxy_auth")
            ):
                return await _authorize_hosted_caller(identity_request(credential), credential, tool, path)
            reset: Final = invoked.set("")
            try:
                response: Final = await client.get(
                    "/user/info",
                    params={
                        "admin_mcp": "true",
                        "mcp_names": "native",
                        **({"mcp_tool": tool, "mcp_path": path} if tool else {}),
                    },
                )
            finally:
                invoked.reset(reset)
            profile: Final = _profile(response, tool)
            if not profile.allow_snapshots and (
                is_no_auth_dev_mode(master, settings) or settings.get("enable_oauth2_proxy_auth")
            ):
                raise AdminError("Access denied")
            return profile

        async def verify(name: str, path: str) -> None:
            current: Final = await authorize(name, path)
            if current.principal != identity.get().principal or name not in current.tools:
                raise AdminError("Access denied")

        async def protected(scope: Scope, receive: Receive, send: Send) -> None:
            _require_enterprise_license()
            request: Final = Request(scope)
            scheme, _, credential = request.headers.get("authorization", "").partition(" ")
            token: Final = caller.set(request)
            try:
                if scheme.lower() != "bearer" or not credential:
                    raise AdminError("Bearer credential required", 401)
                auth: Final = identity.set(await authorize())
                try:
                    await admin_app(scope, receive, send)
                finally:
                    identity.reset(auth)
            except AdminError as exc:
                await JSONResponse({"error": str(exc)}, status_code=exc.status, headers={"Cache-Control": "no-store"})(
                    scope, receive, send
                )
            finally:
                caller.reset(token)

        await load_lazy_features(app, _ADMIN_FEATURES)
        admin_app: Final = _create_http_app(FastMCP, app, client, security, identity, invoked, resource, caller, verify)
        route: Final = Mount("/admin", app=protected, name="admin_mcp")
        async with admin_app.router.lifespan_context(admin_app):
            app.router.routes.insert(0, route)
            try:
                yield
            finally:
                app.router.routes[:] = [existing for existing in app.router.routes if existing is not route]
