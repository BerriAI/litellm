"""Authenticated, non-retrying calls to a fixed LiteLLM management API."""
import asyncio
import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import hashlib
import json
import re
import time
from typing import Any
from urllib.parse import quote

import httpx2
import jsonschema
from mcp import types

from .catalog import BY_NAME, OPERATIONS, Operation, discover
from .config import Config
from .skills import ARCHIVE_TOOLS, FORM_TOOLS, form_parts
from .uploads import FILE_TOOLS, file_parts
from .schema import SchemaError, discovery_schema, tool_schema
from .results import (MAX_RESULT_BYTES, PAGE_BYTES, READ_SCHEMA, RESPONSE_SCHEMA,
                      ResultError, ResultStore, encode, page, select)


DESCRIBE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["name"],
    "properties": {"name": {"type": "string", "description": "Exact name of an enabled administrative tool."},
                   "response": RESPONSE_SCHEMA},
}
HELPERS = {
    "describe_admin_tool": (DESCRIBE_SCHEMA, "Read the complete input schema and annotations of an enabled tool, including all advanced arguments and referenced definitions. Required before using a tool in discovery schema mode. Returns full detail by default; response.view=compact pages unusually large schemas."),
    "read_admin_result": (READ_SCHEMA, "Read an exact saved result without re-executing its operation. Browse fields, array items and string chunks using returned paths/next arguments. view=full returns the entire selected value. Snapshots expire after five minutes; never repeat a write to recover its response."),
}
OFFLINE_SCHEMA = {"properties": {**dict.fromkeys(("body", "query", "path"), {}), "response": RESPONSE_SCHEMA}}


class AdminError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class NotAdmin(AdminError):
    def __init__(self, message: str = "Only current LiteLLM proxy admins may use these tools."):
        super().__init__(message, 403)


class _ProfileRouteDenied(AdminError):
    pass


@dataclass(frozen=True)
class Authorization:
    principal: str
    tools: frozenset[str] | None
    allow_snapshots: bool = False
    changed_by: str | None = None


Authorizer = Callable[[str, str | None, str | None], Awaitable[Authorization]]


def catalog_tool(item: Operation, schema: dict) -> types.Tool:
    effect = ("Read-only." if item.read_only
              else "Changes gateway state; execute only when requested. Never retry an uncertain write.")
    return types.Tool(name=item.name, description=f"{item.summary}. {item.method} {item.path}. {effect}",
        inputSchema=schema, annotations=types.ToolAnnotations(readOnlyHint=item.read_only,
            destructiveHint=not item.read_only, idempotentHint=item.read_only, openWorldHint=True))


def discovered(tool: types.Tool) -> types.Tool:
    return tool.model_copy(update={"input_schema": discovery_schema(tool.input_schema, tool.name),
        "description": tool.description + " Call describe_admin_tool for the complete argument schema before use."})


def helper_tools(*, snapshots: bool = True) -> dict[str, types.Tool]:
    return {name: types.Tool(name=name, description=description, inputSchema=schema, annotations=types.ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False))
        for name, (schema, description) in HELPERS.items() if snapshots or name != "read_admin_result"}


def valid_credential(value: str) -> str:
    if not value or len(value) > 8192 or any(not 33 <= ord(c) <= 126 for c in value):
        raise AdminError("A LiteLLM bearer credential is required.", 401)
    return value


MCP_SECRET_FIELDS = {
    "credentials", "auth_value", "headers", "static_headers", "env", "env_vars", "args", "command",
    "auth_headers", "authorization_header", "aws_secret_access_key", "aws_session_token", "health_check_error",
    "private_key", "service_account_json", "redis_password", "redis_url", "connection_string", "database_url",
    "extra_headers", "cookie", "cookies", "api_token", "webhook_url", "signing_key", "client_key", "key_material",
}


def safe_result(value: Any, credential: str, *, mcp: bool = False, schema: bool = False) -> Any:
    """Keep new virtual keys usable, but never return provider/authentication secrets."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if schema and key in {"properties", "patternProperties", "$defs", "definitions"} and isinstance(item, dict):
                # These keys name arguments. Their values are schemas, not server configuration.
                result[key] = {name: safe_result(spec, credential, mcp=True, schema=True)
                               for name, spec in item.items() if isinstance(spec, (dict, bool))}
                continue
            if mcp and (key.lower() in MCP_SECRET_FIELDS or key.lower().endswith(
                    ("_password", "_api_key", "_secret", "_private_key", "_access_token", "_auth_token"))):
                item = "[redacted]"
            elif (mcp and isinstance(item, str) and key.lower().endswith(("url", "uri", "endpoint", "issuer", "spec_path"))
                  and any(c in item for c in "@?#")):
                item = "[redacted]"
            elif key.lower() == "litellm_params":
                if isinstance(item, str):
                    try:
                        item = json.loads(item)
                    except ValueError:
                        item = {}
                item = {k: v for k, v in item.items() if k in {"model", "litellm_credential_name"}} if isinstance(item, dict) else {}
            elif key.lower() in {"api_key", "token", "access_token", "refresh_token", "password", "secret",
                                 "client_secret", "authorization", "authentication_token", "credential_values"}:
                if not (key.lower() in {"api_key", "token"} and isinstance(item, str) and re.fullmatch(r"[a-f0-9]{64}", item)):
                    item = "[redacted]"
            nested_schema = mcp and key in {"inputSchema", "outputSchema", "input_schema", "output_schema"}
            result[key] = safe_result(item, credential, mcp=mcp, schema=schema or nested_schema)
        return result
    if isinstance(value, list):
        return [safe_result(item, credential, mcp=mcp, schema=schema) for item in value]
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            decoded = None
        if isinstance(decoded, (dict, list)):
            return json.dumps(safe_result(decoded, credential, mcp=mcp))
        return value.replace(credential, "[credential redacted]")
    return value


@dataclass(frozen=True)
class Catalog:
    tools: dict[str, types.Tool]
    operations: dict[str, Operation]
    routes: frozenset[tuple[str, str]]


class Gateway:
    def __init__(self, config: Config, client: httpx2.AsyncClient | None = None, *,
                 authorizer: Authorizer | None = None):
        self.authorizer = authorizer
        self.config = config
        self.client = client
        self._owns_client = client is None
        self._catalog: Catalog | None = None
        self._loaded_at = 0.0
        self._schema_lock = asyncio.Lock()
        self.results = ResultStore()

    async def __aenter__(self):
        if self.client is None:
            self.client = httpx2.AsyncClient(timeout=httpx2.Timeout(30, read=120), follow_redirects=False)
        return self

    async def __aexit__(self, *args):
        self.results.clear()
        if self._owns_client and self.client is not None:
            await self.client.aclose()
            self.client = None

    async def _request(self, method: str, path: str, credential: str, *,
                       tool: str | None = None, read_only: bool | None = None, max_bytes: int = 2_000_000, **kwargs) -> Any:
        assert self.client is not None
        write = method != "GET" if read_only is None else not read_only
        uncertain = " Check gateway state before retrying this change." if write else ""
        try:
            async with self.client.stream(method, self.config.base_url + path,
                    headers={"Authorization": "Bearer " + valid_credential(credential), "Cookie": "", **kwargs.pop("headers", {})},
                    follow_redirects=False, **kwargs) as result:
                if (path == "/user/info" and result.status_code == 403
                        and result.headers.get("x-litellm-error-code") == "key_route_not_allowed"):
                    raise _ProfileRouteDenied("Gateway denied access to the caller profile.", 403)
                if not 200 <= result.status_code < 300:
                    raise AdminError(f"Gateway returned HTTP {result.status_code}." + uncertain, result.status_code)
                if result.status_code == 204 and write:
                    return {"status": 204}
                media = result.headers.get("content-type", "").split(";")[0].strip().lower()
                chunks, size = [], 0
                async for chunk in result.aiter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise AdminError("Result exceeds the upstream byte limit; use pagination or a narrower query." + uncertain)
                    chunks.append(chunk)
        except httpx2.RequestError:
            raise AdminError("Gateway request could not be completed." + uncertain, 504) from None
        try:
            raw = b"".join(chunks)
            if not raw and result.status_code == 202 and tool in {"delete_mcp_server", "delete_mcp_toolset"}:
                return {"status": 202}
            if tool in ARCHIVE_TOOLS and media == "application/zip":
                return raw
            if tool == "get_skill_content" and media == "text/markdown":
                return {"content": raw.decode("utf-8")}
            if media == "text/csv" and (tool == "export_skill_downloads" or path.endswith("/daily/activity/export")):
                return {"csv": raw.decode("utf-8")}
            return json.loads(raw)
        except ValueError:
            raise AdminError("Gateway returned an invalid JSON response." + uncertain, 502) from None

    async def authorize(self, credential: str) -> Authorization:
        return await self._authorization(credential)

    async def _authorization(self, credential: str, *, tool: str | None = None,
                             path: str | None = None) -> Authorization:
        if self.authorizer is not None:
            authorization = await self.authorizer(valid_credential(credential), tool, path)
            if tool is not None and (authorization.tools is None or tool not in authorization.tools):
                raise AdminError("This credential is not allowed to use this admin tool.", 403)
            return authorization
        try:
            return await self._profile_authorization(credential, tool, path, standalone=True)
        except _ProfileRouteDenied:
            return self._scoped_authorization(credential)

    @staticmethod
    def _scoped_authorization(credential: str) -> Authorization:
        digest = hashlib.sha256(credential.encode()).hexdigest()
        return Authorization("scoped:" + digest, None)

    async def authorize_admin(self, credential: str, *, tool: str | None = None,
                              path: str | None = None) -> Authorization:
        """Check the current proxy-admin role and route grant through the management API."""
        return await self._profile_authorization(credential, tool, path, standalone=False)

    async def _profile_authorization(self, credential: str, tool: str | None, path: str | None,
                                     *, standalone: bool) -> Authorization:
        try:
            params = {"admin_mcp": "true"}
            if tool is not None:
                params["mcp_tool"] = tool
            if path is not None:
                params["mcp_path"] = path
            data = await self._request("GET", "/user/info", credential, params=params)
        except AdminError as exc:
            if exc.status != 404:
                raise
            if standalone:
                # A team-owned key can be active without a personal user profile.
                own_key = await self._request("GET", "/key/info", credential)
                info = own_key.get("info") if isinstance(own_key, dict) else None
                if (isinstance(info, dict) and info.get("status") == "active"
                        and info.get("team_id") and info.get("user_id") is None):
                    return self._scoped_authorization(credential)
            data = None
        user = data.get("user_info") if isinstance(data, dict) else None
        if (not isinstance(user, dict)
                or not isinstance(user.get("user_id"), str) or not user["user_id"]
                or data.get("user_id") != user["user_id"] or user.get("blocked")
                or user.get("deleted") or user.get("is_active") is False):
            raise NotAdmin()
        if user.get("user_role") != "proxy_admin":
            if standalone and user.get("user_role"):
                return self._scoped_authorization(credential)
            raise NotAdmin()
        permissions = data.get("admin_mcp_permissions")
        if (not isinstance(permissions, dict) or not isinstance(permissions.get("tools"), list)
                or any(not isinstance(name, str) for name in permissions["tools"])):
            raise AdminError("Gateway cannot verify this credential's admin permissions; upgrade LiteLLM.", 403)
        if tool is not None and permissions.get("action_allowed") is not True:
            raise AdminError("This credential is not allowed to use this admin tool.", 403)
        return Authorization(user["user_id"], frozenset(permissions["tools"]), True, user["user_id"])

    async def tools(self, credential: str) -> dict[str, types.Tool]:
        started = time.monotonic()
        authorization = await self._authorization(credential)
        canonical = (await self._load_tools(credential, refresh_since=started)).tools
        visible = {name: discovered(tool) if self.config.schema_mode == "discovery" else tool
                   for name, tool in canonical.items() if authorization.tools is None or name in authorization.tools}
        return {**visible, **helper_tools(snapshots=authorization.allow_snapshots)}

    def offline_tools(self) -> dict[str, types.Tool]:
        enabled = (item for item in OPERATIONS if self._enabled(item))
        return {**{item.name: discovered(catalog_tool(item, OFFLINE_SCHEMA)) for item in enabled}, **helper_tools()}

    def _enabled(self, item: Operation) -> bool:
        return (not self.config.allowed_tools or item.name in self.config.allowed_tools) and (
            item.read_only or not self.config.read_only)

    async def _load_tools(self, credential: str, *, refresh_since: float = 0) -> Catalog:
        async with self._schema_lock:
            if self._catalog is not None and self._loaded_at >= refresh_since and time.monotonic() - self._loaded_at < 300:
                return self._catalog
            spec = await self._request("GET", "/openapi.json", credential, max_bytes=64_000_000)
            if not isinstance(spec, dict) or not isinstance(spec.get("paths"), dict):
                raise AdminError("Gateway OpenAPI schema is unavailable.", 503)
            selected = {}
            operations = discover(spec["paths"])
            for item in operations.values():
                if not self._enabled(item):
                    continue
                path = spec["paths"].get(item.path, {})
                operation = path.get(item.method.lower())
                if not operation:
                    continue
                if operation.get("operationId") != item.operation_id:
                    continue
                try:
                    schema = tool_schema(spec, path, operation, name=item.name)
                    path_fields = schema["properties"].get("path", {}).get("properties", {})
                    if set(path_fields) != set(re.findall(r"\{(\w+)\}", item.path)):
                        raise SchemaError("Path parameter mismatch")
                    schema["properties"]["response"] = RESPONSE_SCHEMA
                    jsonschema.Draft202012Validator.check_schema(schema)
                except (SchemaError, jsonschema.SchemaError, TypeError, KeyError):
                    continue
                selected[item.name] = catalog_tool(item, schema)
            if not selected:
                raise AdminError("No compatible, enabled admin tools were found on this gateway.", 503)
            routes = frozenset((method.upper(), path) for path, verbs in spec["paths"].items() for method in verbs)
            self._catalog = Catalog(selected, operations, routes)
            self._loaded_at = time.monotonic()
            return self._catalog

    async def call(self, name: str, arguments: dict, credential: str) -> Any:
        # No redundant call to tools(): execution and disclosure each have a
        # fresh authorization check. Roles/identities are never cached.
        operation = name if self.authorizer is not None and name not in HELPERS else None
        authorization = await self._authorization(credential, tool=operation)
        principal = authorization.principal
        loaded_at = self._loaded_at
        catalog = await self._load_tools(credential)
        available = catalog.tools
        if name not in available and name not in HELPERS:
            raise AdminError("This tool is not enabled for this connector.", 403)
        if authorization.tools is not None and name not in authorization.tools and name not in HELPERS:
            raise AdminError("This credential is not allowed to use this admin tool.", 403)
        try:
            schema = HELPERS[name][0] if name in HELPERS else available[name].input_schema
            jsonschema.Draft202012Validator(schema).validate(arguments)
        except jsonschema.ValidationError as exc:
            location = "/" + "/".join(str(p) for p in exc.absolute_path)
            raise AdminError(f"Arguments do not match the complete tool schema at {location}. Use describe_admin_tool for all accepted fields.") from None
        if name == "describe_admin_tool" and arguments["name"] not in catalog.operations:
            raise AdminError("This operation is not in the admin connector catalog.", 404)
        if name == "describe_admin_tool" and authorization.tools is not None and arguments["name"] not in authorization.tools:
            raise AdminError("This credential is not allowed to use this admin tool.", 403)
        if name in HELPERS:
            return await self._helper(name, arguments, credential, principal, available)
        if loaded_at != self._loaded_at:
            # Discovery awaited upstream I/O; check the original principal
            # again before execution, without caching or rebinding identity.
            await self._verify(credential, principal)
        view = arguments.get("response", {}).get("view", self.config.response_view)
        return await self._execute(catalog, name, arguments, credential, principal, view)

    async def _verify(self, credential: str, principal: str, *, tool: str | None = None,
                      path: str | None = None):
        authorization = await self._authorization(credential, tool=tool, path=path)
        if authorization.principal != principal:
            raise AdminError("Admin identity changed during the request. Inspect gateway state before retrying.", 403)

        return authorization

    def _view(self, name: str, value: Any, credential: str, principal: str, view: str,
              path: str | None = None) -> Any:
        if view == "compact" and len(encode(value)) > PAGE_BYTES:
            token = self.results.put(name, value, credential, principal, route=path)
            if token is not None:
                return page(self.results.get(token, credential, principal), token)
        return value

    async def _helper(self, name, arguments, credential, principal, available):
        try:
            if name == "describe_admin_tool":
                target = arguments["name"]
                if target not in available:
                    raise AdminError("This tool is not enabled for this connector.", 403)
                result = available[target].model_dump(by_alias=True, exclude_none=True, mode="json")
                authorization = await self._verify(credential, principal, tool=target)
                return self._view("schema:" + target, result, credential, principal,
                                  arguments.get("response", {}).get("view", "full") if authorization.allow_snapshots else "full")
            token = arguments["result_id"]
            item = self.results.get(token, credential, principal)
            if item.source.removeprefix("schema:") not in available:
                raise AdminError("The source operation is no longer enabled.", 403)
            if arguments.get("view", "page") == "full":
                if any(k in arguments for k in ("offset", "limit", "max_chars")):
                    raise AdminError("Full reads do not accept pagination arguments.")
                result = select(json.loads(item.raw), arguments.get("path", ""))
            else:
                result = page(item, token, **{k: v for k, v in arguments.items() if k not in {"result_id", "view"}})
            authorization = await self._verify(credential, principal, tool=item.source.removeprefix("schema:"), path=item.route)
            if not authorization.allow_snapshots:
                raise AdminError("Saved results are unavailable for this identity.", 403)
            return result
        except ResultError as exc:
            raise AdminError(str(exc), 404) from None

    async def _execute(self, catalog, name, arguments, credential, principal, view):
        item = catalog.operations[name]
        path = item.path
        for field, value in arguments.get("path", {}).items():
            value = str(value)
            # Only fallback model names can span multiple path segments.
            qualified = item.path == "/fallback/{model}" and field == "model"
            parts = value.split("/") if qualified else [value]
            if any(part in {"", ".", ".."} or any(c in part for c in ("/", "\\", "%", "\r", "\n", "\x00"))
                   for part in parts):
                raise AdminError("Invalid resource identifier.")
            path = path.replace("{" + field + "}", "/".join(quote(part, safe="") for part in parts))
        # Static routes such as /server/submissions must use their own tool grant.
        if path != item.path and (item.method, path) in catalog.routes:
            raise AdminError("Invalid resource identifier.")
        query = []
        for field, value in arguments.get("query", {}).items():
            if value is None:
                continue
            for part in value if isinstance(value, list) else [value]:
                query.append((field, json.dumps(part) if isinstance(part, (dict, bool)) else str(part)))
        body, headers = {}, {}
        if "body" in arguments:
            if name in FILE_TOOLS:
                try:
                    body = {"files": file_parts(name, arguments["body"])}
                except ValueError:
                    raise AdminError("Supply a valid inline file within the size limit.") from None
            elif name in FORM_TOOLS:
                try:
                    body = {"files": form_parts(arguments["body"])}
                except ValueError:
                    raise AdminError("Supply valid SKILL.md text or a base64 ZIP up to 10 MiB.") from None
            elif arguments["body"] is None:
                # httpx's json=None means "no body", not the JSON value null.
                body = {"content": b"null"}
                headers["Content-Type"] = "application/json"
            else:
                body = {"json": arguments["body"]}
        authorization = await self._verify(credential, principal, tool=name, path=path)
        if authorization.changed_by is not None:
            headers["litellm-changed-by"] = authorization.changed_by
        result = await self._request(item.method, path, credential, params=query, **body,
            tool=name, read_only=item.read_only, max_bytes=MAX_RESULT_BYTES,
            headers=headers)
        authorization = await self._verify(credential, principal, tool=name, path=path)
        if isinstance(result, bytes):
            # Treat archives as opaque. Never run text substitutions on base64 data.
            return {"zip_base64": base64.b64encode(result).decode("ascii")}
        sanitized = safe_result(result, credential, mcp=name not in BY_NAME or item.path.startswith((
            "/v1/mcp/", "/credentials", "/config", "/get/", "/update/", "/router/", "/cache/", "/coordination_redis/",
            "/guardrails", "/v2/guardrails", "/v1/agents", "/search_tools", "/subscription_accounts/", "/health",
            "/callbacks/", "/audit", "/cloudzero/", "/vantage/", "/vector_store/", "/v1/vector_store/", "/settings",
        )))
        return self._view(name, sanitized, credential, principal, view if authorization.allow_snapshots else "full", path=path)
