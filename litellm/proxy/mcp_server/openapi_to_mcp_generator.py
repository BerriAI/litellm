"""
This module is used to generate MCP tools from OpenAPI specs.
"""

import asyncio
import contextvars
import json
import math
import os
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from pathlib import PurePosixPath
from typing import (
    ClassVar,
    Final,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    cast,  # noqa: TID251  # existing OpenAPI Protocol fields have no runtime schema
    overload,
)
from urllib.parse import quote

import httpx
import yaml
from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, Required
from yaml.events import AliasEvent, ScalarEvent
from yaml.nodes import MappingNode, Node, ScalarNode

import litellm
from litellm.litellm_core_utils.core_helpers import iter_items, require_attributes
from litellm.llms.custom_httpx.http_handler import MaskedHTTPStatusError
from litellm.proxy.mcp_server.exceptions import (
    MCPOpenApiUpstreamError,
    MCPUpstreamAuthError,
)

# Tool names emitted from OpenAPI specs must work across all major LLM providers.
# OpenAI/Anthropic/Bedrock all enforce a character class roughly equivalent to
# ^[a-zA-Z0-9_-]+$ on tool names. Many specs (notably GitHub's REST API) use
# tag-namespaced operationIds like "actions/download-job-logs-for-workflow-run"
# which include '/'. Sanitize here so the same regex passes everywhere downstream.
_OPENAPI_TOOL_NAME_INVALID_CHARS: Final = re.compile(r"[^a-zA-Z0-9_-]")
OPENAPI_TOOL_NAME_MAX_LEN: Final = 128

_OPENAPI_TOOL_NAME_MAX_LEN: Final = OPENAPI_TOOL_NAME_MAX_LEN
_OPENAPI_DOCUMENT: Final = TypeAdapter(dict[str, object])
_DECODED_SPEC: Final = TypeAdapter(object)
_MAX_YAML_INT_LENGTH: Final = 1024
# YAML 1.2 core scalars; isolate these from PyYAML's global YAML 1.1 resolver.
_YAML_SCALARS: Final = {
    "tag:yaml.org,2002:null": re.compile(r"^(?:null|Null|NULL|~|)$"),
    "tag:yaml.org,2002:bool": re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    "tag:yaml.org,2002:int": re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"),
    "tag:yaml.org,2002:float": re.compile(
        r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
    ),
}


def sanitize_openapi_tool_name(raw_name: str) -> str:
    """Map an OpenAPI operationId / fallback to a provider-safe tool name.

    Replaces any character outside ``[a-zA-Z0-9_-]`` with ``_`` and caps the
    result at 128 chars (the most restrictive of the major providers).
    Lowercased to match the existing convention in
    ``register_tools_from_openapi``.
    """
    if not raw_name:
        return raw_name
    sanitized: Final = _OPENAPI_TOOL_NAME_INVALID_CHARS.sub("_", raw_name).lower()
    return sanitized[:OPENAPI_TOOL_NAME_MAX_LEN]


from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import (
    SSRFError,
    async_safe_get,
    hop_headers_for_request,
    is_configured_or_allowlisted_url,
    pinned_sni_hop_options,
    redirect_keeps_origin,
    validate_url,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    default_cached_client_timeout,
    get_async_httpx_client,
    header_value,
    httpxSpecialProvider,
)
from litellm.proxy.mcp_server.tool_outcome import JsonResult, TextResult, parse_http_body
from litellm.proxy.mcp_server.tool_registry import (
    global_mcp_tool_registry,
)
from litellm.types.mcp import MCPAuthType, credential_redirect_hook, custom_credential_slot, has_header


class _OpenAPIJSONSchema(TypedDict, total=False):
    properties: Mapping[str, object]
    type: ReadOnly[str]


class _OpenAPIParameter(TypedDict, total=False):
    name: Required[ReadOnly[str]]
    description: ReadOnly[str]
    required: ReadOnly[bool]
    schema: ReadOnly[_OpenAPIJSONSchema]


class _OpenAPIMediaType(TypedDict, total=False):
    schema: _OpenAPIJSONSchema


class _OpenAPIRequestBody(TypedDict, total=False):
    description: str
    required: bool
    content: Mapping[str, _OpenAPIMediaType]


class _OpenAPIOperation(TypedDict, total=False):
    operationId: str
    summary: str
    description: str
    parameters: Sequence[_OpenAPIParameter]
    requestBody: _OpenAPIRequestBody


_OpenAPIMethod: TypeAlias = Literal["get", "post", "put", "delete", "patch"]


class _OpenAPIPathItem(Protocol):
    def __contains__(self, key: object, /) -> bool: ...

    def __getitem__(self, key: _OpenAPIMethod, /) -> _OpenAPIOperation: ...

    @overload
    def get(self, key: _OpenAPIMethod, /) -> _OpenAPIOperation | None: ...

    @overload
    def get(
        self, key: Literal["parameters"], default: Sequence[_OpenAPIParameter], /
    ) -> Sequence[_OpenAPIParameter]: ...


class _OpenAPIComponents(TypedDict, total=False):
    parameters: Mapping[str, _OpenAPIParameter]


class _OpenAPIServer(TypedDict):
    url: ReadOnly[str]


class _OpenAPISpec(TypedDict, total=False):
    paths: ReadOnly[Mapping[str, _OpenAPIPathItem]]
    components: ReadOnly[_OpenAPIComponents]
    servers: ReadOnly[Sequence[_OpenAPIServer]]
    host: ReadOnly[str]
    schemes: ReadOnly[Sequence[str]]
    basePath: ReadOnly[str]


_JSON_ARGUMENT: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_NO_REQUEST_BODY: Final[_OpenAPIRequestBody] = {}
_FORM_MEDIA_TYPE: Final = "application/x-www-form-urlencoded"
_ARGUMENT_HEADER_NAME: Final = re.compile(r"[A-Za-z0-9-]+")
_UNSETTABLE_HEADERS: Final = frozenset(
    (
        "accept",
        "authorization",
        "connection",
        "content-length",
        "content-type",
        "cookie",
        "host",
        "proxy-authorization",
        "transfer-encoding",
    )
)

# Store the base URL and headers globally
BASE_URL: Final = ""
HEADERS: Final[dict[str, str]] = {}

# Per-request auth header override for BYOK servers.
# Set this ContextVar before calling a local tool handler to inject the user's
# stored credential into the HTTP request made by the tool function closure.
request_auth_header: Final[contextvars.ContextVar[str | None]] = contextvars.ContextVar(
    "_request_auth_header", default=None
)

_request_auth_header: Final = request_auth_header

# Per-request extra headers forwarded from the client request.
# Populated from MCPServer.extra_headers names matched against raw request
# headers in server.py before dispatching to a local/OpenAPI tool handler.
request_extra_headers: Final[contextvars.ContextVar[dict[str, str] | None]] = contextvars.ContextVar(
    "_request_extra_headers", default=None
)

_request_extra_headers: Final = request_extra_headers

# Per-request headers carrying the gateway-resolved upstream credential
# (stored per-user OAuth token, minted M2M token, exchanged OBO token).
# Set from MCPServerManager.resolve_openapi_upstream_auth; authoritative
# over every other Authorization source in _merge_openapi_tool_request_headers.
request_resolved_auth_headers: Final[contextvars.ContextVar[dict[str, str] | None]] = contextvars.ContextVar(
    "_request_resolved_auth_headers", default=None
)

_request_resolved_auth_headers: Final = request_resolved_auth_headers

_request_upstream_url: Final[contextvars.ContextVar[str | None]] = contextvars.ContextVar(
    "_request_upstream_url", default=None
)

# Set when the tool destination passed only through validate_url: each hop then connects to the
# checked address, as async_safe_get does. Holds (checked_url, requested_url) for the hop in flight.
_pin_tool_destination: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar(
    "_pin_tool_destination", default=False
)
_pinned_hop: Final[contextvars.ContextVar[tuple[str, str] | None]] = contextvars.ContextVar("_pinned_hop", default=None)


def _sanitize_path_parameter_value(param_value: object, param_name: str) -> str:
    """Ensure path params cannot introduce directory traversal."""
    if param_value is None:
        return ""

    value_str: Final = str(param_value)
    if value_str == "":
        return ""

    normalized_value: Final = value_str.replace("\\", "/")
    if "/" in normalized_value:
        raise ValueError(f"Path parameter '{param_name}' must not contain path separators")

    if any(part in {".", ".."} for part in PurePosixPath(normalized_value).parts):
        raise ValueError(f"Path parameter '{param_name}' cannot include '.' or '..' segments")

    return quote(value_str, safe="")


def _is_empty_argument(value: object) -> bool:
    return value in (None, "", [], {})


def load_openapi_spec(filepath: str) -> _OpenAPISpec:
    """
    Sync wrapper. For URL specs, use the shared/custom MCP httpx client.
    """
    try:
        # If we're already inside an event loop, prefer the async function.
        asyncio.get_running_loop()
        raise RuntimeError(
            "load_openapi_spec() was called from within a running event loop. "
            "Use 'await load_openapi_spec_async(...)' instead."
        )
    except RuntimeError as e:
        # "no running event loop" is fine; other RuntimeErrors we re-raise
        if "no running event loop" not in str(e).lower():
            raise
    return asyncio.run(load_openapi_spec_async(filepath))


def _has_nonspecific_tag(event: ScalarEvent) -> bool:
    match event:
        case ScalarEvent(tag="!"):
            return True
        case _:
            return False


def _scalar_text(node: ScalarNode) -> str:
    match node:
        case ScalarNode(value=str() as text):
            return text
        case _:
            raise ValueError("Invalid YAML OpenAPI spec")


class _NodePairs(Protocol):
    @property
    def value(self) -> object: ...


def _mapping_keys(node: MappingNode) -> Iterator[object]:
    for pair in iter_items(require_attributes(node, _NodePairs, "value").value):
        key, _ = iter_items(pair)
        yield key


class _OpenAPISafeLoader(yaml.SafeLoader):
    yaml_implicit_resolvers: ClassVar[Mapping[str | None, Sequence[tuple[str, re.Pattern[str]]]]] = {  # pyright: ignore[reportIncompatibleVariableOverride]  # PyYAML resolver tables are class state
        None: list(_YAML_SCALARS.items())
    }

    def compose_node(self, parent: Node | None, index: int) -> Node | None:
        event: Final[object] = self.peek_event()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # incomplete PyYAML event stubs
        if isinstance(event, AliasEvent):
            raise ValueError("YAML aliases are not supported in OpenAPI specs")  # noqa: TRY004  # callers handle malformed documents as ValueError
        node: Final = super().compose_node(parent, index)
        # PyYAML otherwise implicitly resolves even an explicit nonspecific ! tag.
        if isinstance(event, ScalarEvent) and _has_nonspecific_tag(event) and isinstance(node, ScalarNode):
            node.tag = "tag:yaml.org,2002:str"
        return node

    def construct_object(self, node: Node, deep: bool = False) -> object:
        pattern: Final = _YAML_SCALARS.get(node.tag)
        if pattern is not None:
            if not isinstance(node, ScalarNode):
                raise ValueError("Invalid YAML OpenAPI spec")
            scalar: Final = _scalar_text(node)
            if node.tag == "tag:yaml.org,2002:int" and len(scalar) > _MAX_YAML_INT_LENGTH:
                raise ValueError("YAML integer is too long in OpenAPI spec")
            if pattern.fullmatch(scalar) is None:
                raise ValueError("Invalid YAML OpenAPI spec")
            if node.tag == "tag:yaml.org,2002:int":
                # YAML 1.2 decimal values with leading zeroes are not octal.
                return int(scalar, 0 if scalar.startswith(("0o", "0x")) else 10)
            if node.tag == "tag:yaml.org,2002:float":
                value: Final = self.construct_yaml_float(node)
                if not math.isfinite(value):
                    raise ValueError("Invalid YAML OpenAPI spec")
                return value
        elif node.tag not in {"tag:yaml.org,2002:str", "tag:yaml.org,2002:seq", "tag:yaml.org,2002:map"} or (
            node.tag == "tag:yaml.org,2002:str" and not isinstance(node, ScalarNode)
        ):
            raise ValueError("Invalid YAML OpenAPI spec")
        if isinstance(node, MappingNode) and any(
            not isinstance(key, ScalarNode) or key.tag != "tag:yaml.org,2002:str" for key in _mapping_keys(node)
        ):
            raise ValueError("Invalid YAML OpenAPI spec")
        return super().construct_object(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # incomplete PyYAML stubs
            node, deep
        )


def _validate_openapi_spec(value: object) -> _OpenAPISpec:
    try:
        document: Final = _OPENAPI_DOCUMENT.validate_python(value)
    except ValidationError as exc:
        raise ValueError("OpenAPI spec must be a JSON or YAML object") from exc
    return cast(_OpenAPISpec, document)  # cast-ok: preserve existing lazy OpenAPI Protocol validation


def _parse_openapi_spec(content: str | bytes) -> _OpenAPISpec:
    try:
        return _validate_openapi_spec(_DECODED_SPEC.validate_python(json.loads(content)))
    except json.JSONDecodeError:
        try:
            return _validate_openapi_spec(_DECODED_SPEC.validate_python(yaml.load(content, Loader=_OpenAPISafeLoader)))
        except (yaml.YAMLError, RecursionError) as exc:
            raise ValueError("Invalid YAML OpenAPI spec") from exc


async def load_openapi_spec_async(filepath: str, *, max_bytes: int | None = None) -> _OpenAPISpec:
    if filepath.startswith("http://") or filepath.startswith("https://"):
        client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.MCP)
        r: Final[httpx.Response] = (
            await async_safe_get(client, filepath)
            if max_bytes is None
            else await async_safe_get(client, filepath, max_response_bytes=max_bytes)
        )
        r.raise_for_status()
        return await asyncio.to_thread(_parse_openapi_spec, r.content)

    # fallback: local file
    return await asyncio.to_thread(_load_openapi_file, filepath)


def _load_openapi_file(filepath: str) -> _OpenAPISpec:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"OpenAPI spec not found at {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        return _parse_openapi_spec(f.read())


def get_base_url(spec: _OpenAPISpec, spec_path: str | None = None) -> str:
    """Extract base URL from OpenAPI spec."""
    # OpenAPI 3.x
    if "servers" in spec and spec["servers"]:
        server_url: Final[str] = spec["servers"][0]["url"]

        # If the server URL is relative (starts with /), derive base from spec_path
        if server_url.startswith("/") and spec_path:
            if spec_path.startswith("http://") or spec_path.startswith("https://"):
                # Extract base URL from spec_path (e.g., https://petstore3.swagger.io/api/v3/openapi.json)
                # Combine domain with the relative server URL
                from urllib.parse import urlparse

                parsed: Final = urlparse(spec_path)
                base_domain: Final = f"{parsed.scheme}://{parsed.netloc}"
                full_base_url: Final = base_domain + server_url
                verbose_logger.info(
                    "OpenAPI spec has relative server URL '%s'. Deriving base from spec_path: %s",
                    server_url,
                    full_base_url,
                )
                return full_base_url

        return server_url
    # OpenAPI 2.x (Swagger)
    elif "host" in spec:
        scheme: Final[str] = spec.get("schemes", ["https"])[0]
        base_path: Final[str] = spec.get("basePath", "")
        return f"{scheme}://{spec['host']}{base_path}"

    # Fallback: derive base URL from spec_path if it's a URL
    if spec_path and (spec_path.startswith("http://") or spec_path.startswith("https://")):
        for suffix in [
            "/openapi.json",
            "/openapi.yaml",
            "/swagger.json",
            "/swagger.yaml",
        ]:
            if spec_path.endswith(suffix):
                base_url = spec_path[: -len(suffix)]
                verbose_logger.info("No server info in OpenAPI spec. Using derived base URL: %s", base_url)
                return base_url

        if spec_path.split("/")[-1].endswith((".json", ".yaml", ".yml")):
            base_url = "/".join(spec_path.split("/")[:-1])
            verbose_logger.info("No server info in OpenAPI spec. Using derived base URL: %s", base_url)
            return base_url

    return ""


def _resolve_ref(
    param: _OpenAPIParameter, component_params: Mapping[str, _OpenAPIParameter]
) -> _OpenAPIParameter | None:
    """Resolve a single parameter, following a $ref if present.

    Returns the resolved param dict, or None if the $ref target is absent from
    components (so callers can skip/filter it rather than propagating a stub
    with name=None that would corrupt deduplication).
    """
    ref: Final[str] = param.get("$ref", "")
    if not ref.startswith("#/components/parameters/"):
        return param
    return component_params.get(ref.split("/")[-1])


def _resolve_param_list(
    raw: Sequence[_OpenAPIParameter], component_params: Mapping[str, _OpenAPIParameter]
) -> list[_OpenAPIParameter]:
    """Resolve $refs in a parameter list, dropping any unresolvable entries."""
    candidates: Final = (_resolve_ref(p, component_params) for p in raw)
    return [resolved for resolved in candidates if resolved is not None and resolved.get("name")]


def resolve_operation_params(
    operation: _OpenAPIOperation,
    path_item: _OpenAPIPathItem,
    components: _OpenAPIComponents,
) -> _OpenAPIOperation:
    """Return a copy of *operation* with fully-resolved, merged parameters.

    Handles two common patterns in real-world OpenAPI specs:

    1. **$ref parameters** — ``{"$ref": "#/components/parameters/per-page"}``
       instead of inline objects.  Each ref is resolved against
       ``components["parameters"]``; unresolvable refs are silently dropped so
       they cannot corrupt the deduplication set with ``(None, None)`` keys.

    2. **Path-level parameters** — params defined on the path item that apply
       to every HTTP method on that path (e.g. ``owner``, ``repo``).  They are
       merged with the operation-level params; operation-level wins when the
       same ``name`` + ``in`` combination appears in both.
    """
    component_params: Final[Mapping[str, _OpenAPIParameter]] = components.get("parameters", {})
    path_level: Final = _resolve_param_list(path_item.get("parameters", []), component_params)
    op_level: Final = _resolve_param_list(operation.get("parameters", []), component_params)
    op_keys: Final = {(p["name"], p.get("in")) for p in op_level}
    merged: Final = [p for p in path_level if (p["name"], p.get("in")) not in op_keys] + op_level
    result: Final[_OpenAPIOperation] = {**operation, "parameters": merged}
    return result


def extract_parameters(operation: _OpenAPIOperation) -> tuple[Sequence[str], Sequence[str], Sequence[str]]:
    """Extract parameter names from OpenAPI operation."""
    # OpenAPI 3.x and 2.x parameters
    named: Final = tuple(param for param in operation.get("parameters", ()) if "name" in param)
    path_params: Final = [param["name"] for param in named if param.get("in") == "path"]
    query_params: Final = [param["name"] for param in named if param.get("in") == "query"]
    declared_body_params: Final = [param["name"] for param in named if param.get("in") == "body"]

    # OpenAPI 3.x requestBody
    body_params: Final = [*declared_body_params, "body"] if "requestBody" in operation else declared_body_params

    return path_params, query_params, body_params


def _names_in(operation: _OpenAPIOperation, location: str) -> tuple[str, ...]:
    return tuple(
        param["name"] for param in operation.get("parameters", ()) if "name" in param and param.get("in") == location
    )


def _json_media(operation: _OpenAPIOperation) -> _OpenAPIMediaType | None:
    content: Final = operation.get("requestBody", _NO_REQUEST_BODY).get("content", {})
    return next((media for name, media in content.items() if "json" in name.lower()), None)


def _form_media(operation: _OpenAPIOperation) -> _OpenAPIMediaType | None:
    if _json_media(operation) is not None:
        return None
    content: Final = operation.get("requestBody", _NO_REQUEST_BODY).get("content", {})
    return next((media for name, media in content.items() if name.lower().startswith(_FORM_MEDIA_TYPE)), None)


def _declares_object_body(operation: _OpenAPIOperation) -> bool:
    declared: Final = next((param for param in operation.get("parameters", ()) if param.get("in") == "body"), None)
    schema: Final = (_json_media(operation) or declared or {}).get("schema", {})
    return schema.get("type") == "object" or "properties" in schema


def _header_value(value: JsonValue) -> str | bytes:
    items: Final = value if isinstance(value, list) else (value,)
    text: Final = ",".join(item if isinstance(item, str) else json.dumps(item) for item in items)
    return text if text.isascii() else text.encode()  # httpx only encodes ASCII text itself


def _form_value(value: JsonValue) -> JsonValue:
    if isinstance(value, list):
        return [json.dumps(item) if isinstance(item, (dict, list)) else item for item in value]
    return json.dumps(value) if isinstance(value, dict) else value


def _form_fields(body: object) -> Mapping[str, JsonValue]:
    fields: Final = _JSON_ARGUMENT.validate_python(body)
    return {name: _form_value(value) for name, value in fields.items()} if isinstance(fields, dict) else {}


def _json_body(arguments: Mapping[str, object], body_params: Sequence[str], wraps_list: bool) -> object:
    if not body_params:
        return None
    candidates: Final = tuple(arguments.get(name, {}) for name in ("body", *body_params))
    body: Final = next((value for value in candidates if value), candidates[-1])
    if isinstance(body, dict if wraps_list else (dict, list)):
        return body
    if not body:
        return None
    if not isinstance(body, str):
        return {"data": body}
    try:
        return _DECODED_SPEC.validate_python(json.loads(body))
    except json.JSONDecodeError:
        return {"data": body}


def _with_header_arguments(
    headers: Mapping[str, str], header_params: Sequence[str], arguments: Mapping[str, object]
) -> dict[str, str | bytes]:
    """Add the caller's header arguments under every header already set, so none can replace an operator's value."""
    reserved: Final = _UNSETTABLE_HEADERS | {name.lower() for name in headers}
    return {
        **{
            name: _header_value(_JSON_ARGUMENT.validate_python(arguments[name]))
            for name in header_params
            if _ARGUMENT_HEADER_NAME.fullmatch(name)
            and name.lower() not in reserved
            and not _is_empty_argument(arguments.get(name))
        },
        **headers,
    }


def build_input_schema(operation: _OpenAPIOperation) -> dict[str, object]:
    """Build MCP input schema from OpenAPI operation."""
    properties: Final = {}
    required: Final[list[str]] = []

    # Process parameters
    if "parameters" in operation:
        for param in operation["parameters"]:
            if "name" not in param:
                continue
            param_name = param["name"]
            param_schema = param.get("schema", {})
            param_type = param_schema.get("type", "string")

            properties[param_name] = {
                "type": param_type,
                "description": param.get("description", ""),
            }

            if param.get("required", False):
                required.append(param_name)

    # Process requestBody (OpenAPI 3.x)
    if "requestBody" in operation:
        request_body: Final[_OpenAPIRequestBody] = operation["requestBody"]
        content: Final[Mapping[str, _OpenAPIMediaType]] = request_body.get("content", {})

        # Try to get JSON schema
        media: Final = content.get("application/json") or _form_media(operation)
        if media is not None:
            schema: Final[_OpenAPIJSONSchema] = media.get("schema", {})
            description: Final = request_body.get("description", "Request body")
            items: Final = schema.get("items", {})
            properties["body"] = (
                {"type": "array", "description": description, "items": {} if "$ref" in json.dumps(items) else items}
                if schema.get("type") == "array"
                else {"type": "object", "description": description, "properties": schema.get("properties", {})}
            )
            if request_body.get("required", False):
                required.append("body")

    return {
        "type": "object",
        "properties": properties,
        "required": required if required else [],
    }


async def _drop_credential_across_origin(request: httpx.Request) -> None:
    """Apply this request's cross-origin credential guard, if it needs one.

    Reads the per-request context rather than closing over it so the hook is one stable object, which
    keeps the guarded client cacheable. A closure would key a new entry per call, and the handler it
    built would never be closed.
    """
    guard: Final = credential_redirect_hook(
        _request_upstream_url.get() or "", custom_credential_slot(request_resolved_auth_headers.get())
    )
    if guard is not None:
        await guard(request)


async def _keep_redirects_on_starting_origin(request: httpx.Request) -> None:
    if not getattr(litellm, "user_url_validation", True):
        return
    if not redirect_keeps_origin(_request_upstream_url.get() or "", str(request.url)):
        raise SSRFError("OpenAPI tool redirects must stay on the starting origin")


async def _validated_tool_url(url: str) -> tuple[str, str]:
    try:
        return await asyncio.to_thread(validate_url, url)
    except SSRFError:
        raise SSRFError(
            "OpenAPI tool destination is not allowed. If it is a legitimate internal service, "
            "add its host to `user_url_allowed_hosts` in general_settings."
        ) from None


async def _check_tool_destination(url: str, configured_urls: Collection[str]) -> bool:
    """Send to an operator-configured origin or an allowed host as typed; any other destination must pass
    validate_url, and returns True so each hop connects to the checked address."""
    if not getattr(litellm, "user_url_validation", True):
        return False
    if is_configured_or_allowlisted_url(url, configured_urls):
        return False
    await _validated_tool_url(url)
    return True


async def _connect_to_checked_address(request: httpx.Request) -> None:
    if not _pin_tool_destination.get():
        return
    requested_url: Final = str(request.url)
    checked_url, host = await _validated_tool_url(requested_url)
    if checked_url == requested_url:
        return
    extensions, sni_rewritten = pinned_sni_hop_options(
        _upstream_client(), requested_url, checked_url, request.extensions
    )
    request.url = httpx.URL(checked_url)  # rebind-ok: update HTTPX hop
    request.headers.update(hop_headers_for_request({}, host, close_connection=sni_rewritten))
    if extensions is not None:
        request.extensions = dict(extensions)  # rebind-ok: update HTTPX hop
    _pinned_hop.set((str(request.url), requested_url))


async def _restore_requested_url(response: httpx.Response) -> None:
    """Resolve redirects and report errors against the requested hostname rather than the checked address."""
    pinned: Final = _pinned_hop.get()
    if pinned is not None and str(response.request.url) == pinned[0]:
        response.request.url = httpx.URL(pinned[1])  # rebind-ok: update HTTPX hop


def _upstream_client() -> AsyncHTTPHandler:
    """The HTTP client for one upstream call, guarded when a credential rides a custom slot.

    A resolved credential outside ``Authorization`` is not stripped across origins by the client
    itself, so this arm installs the same hook the MCP client uses. Both variants come from the
    shared cache, so a guarded call reuses its connection pool like any other.
    """
    guards_credential: Final = custom_credential_slot(request_resolved_auth_headers.get()) is not None
    hooks: Final = [
        _keep_redirects_on_starting_origin,
        *([_drop_credential_across_origin] if guards_credential else []),
        _connect_to_checked_address,
    ]
    return get_async_httpx_client(
        llm_provider=httpxSpecialProvider.MCP,
        params={
            "event_hooks": {"request": hooks, "response": [_restore_requested_url]},
            "timeout": default_cached_client_timeout(),
        },
    )


def _merge_openapi_tool_request_headers(
    static_headers: Mapping[str, str],
) -> dict[str, str]:
    """Merge static closure headers with per-request ContextVar overrides.

    Precedence (highest to lowest):
        1. ``_request_resolved_auth_headers`` — the gateway-resolved upstream
           credential (stored per-user OAuth token, minted M2M token,
           exchanged OBO token). The resolver is authoritative: a BYOK or
           forwarded ``Authorization`` must not shadow it, mirroring
           ``_resolve_v2_auth`` on the MCPClient path
        2. ``_request_auth_header`` — BYOK override of ``Authorization``
        3. ``static_headers`` — operator-configured headers baked into the
           tool closure at registration time
        4. ``_request_extra_headers`` — per-request headers forwarded from
           the MCP caller (allowlisted by ``MCPServer.extra_headers``)

    This matches the existing MCP invariant in
    :func:`litellm.proxy.mcp_server.utils.merge_mcp_headers`
    and the managed MCP path, where ``static_headers`` always wins over
    caller-forwarded headers. Keeping the same precedence here prevents an
    authenticated caller from overriding an operator-configured value
    (e.g. a tenant id or upstream API key) by sending the same header name.

    Header names are compared case-insensitively so different casing cannot
    bypass the precedence rules.
    """
    request_extra: Final = request_extra_headers.get() or {}
    static: Final = static_headers or {}

    static_lower_names: Final = {k.lower() for k in static}
    effective_headers: dict[str, str] = {k: v for k, v in request_extra.items() if k.lower() not in static_lower_names}
    effective_headers.update(static)

    override_auth: Final = request_auth_header.get()
    if override_auth:
        for existing in [k for k in effective_headers if k.lower() == "authorization"]:
            del effective_headers[existing]
        effective_headers["Authorization"] = override_auth

    resolved_auth_headers: Final = request_resolved_auth_headers.get() or {}
    for name, value in resolved_auth_headers.items():
        for existing in [k for k in effective_headers if k.lower() == name.lower()]:
            del effective_headers[existing]
        effective_headers[name] = value

    return effective_headers


def _raise_for_upstream_failure(
    response: httpx.Response,
    upstream: str,
    relays_upstream_auth: bool,
    sent_authorization: bool,
) -> None:
    """Turn a non-2xx upstream response into the right typed failure, or return for a 2xx.

    Both call sites feed this: ``get`` hands back the response for a 4xx, while post/put/patch/delete
    raise ``MaskedHTTPStatusError`` from inside the HTTP handler, so without one classifier the
    non-GET tools would keep serving an error body as tool output.

    Only the client-forwarded modes carry the caller's own upstream token, so only they can act on a
    401 by re-authenticating; ``_call_regular_mcp_tool`` gates its re-auth signal the same way. Every
    other status carries the code alone, never the upstream's body, which crosses a trust boundary.
    """
    if response.status_code < 400:
        return
    if response.status_code == 401 and relays_upstream_auth:
        raise MCPUpstreamAuthError(
            status_code=response.status_code,
            www_authenticate=header_value(response.headers, "www-authenticate"),
            server_name=upstream,
            client_reauth=sent_authorization,
        )
    raise MCPOpenApiUpstreamError(response.status_code, upstream)


def create_tool_function(
    path: str,
    method: str,
    operation: _OpenAPIOperation,
    base_url: str,
    headers: dict[str, str] | None = None,
    server_label: str | None = None,
    relays_upstream_auth: bool = False,
    auth_type: MCPAuthType = None,
    upstream_token_header: str | None = None,
    configured_urls: Collection[str] = (),
):
    """Create a tool function for an OpenAPI operation.

    This function creates an async tool function that can be called with
    keyword arguments. Parameter names from the OpenAPI spec are accessed
    directly via **kwargs, avoiding syntax errors from invalid Python identifiers.

    Args:
        path: API endpoint path
        method: HTTP method (get, post, put, delete, patch)
        operation: OpenAPI operation object
        base_url: Base URL for the API
        headers: Optional headers to include in requests (e.g., authentication)

    Returns:
        An async function that accepts **kwargs and makes the HTTP request
    """
    if headers is None:
        headers = {}

    path_params, query_params, body_params = extract_parameters(operation)
    header_params: Final = _names_in(operation, "header")
    form_params: Final = _names_in(operation, "formData")
    sends_form: Final = _form_media(operation) is not None
    wraps_list_body: Final = _declares_object_body(operation)
    original_method: Final = method.lower()

    async def tool_function(**kwargs: object) -> TextResult | JsonResult:
        """
        Dynamically generated tool function.

        Accepts keyword arguments where keys are the original OpenAPI parameter names.
        The function safely handles parameter names that aren't valid Python identifiers
        by using **kwargs instead of named parameters.
        """
        effective_headers: Final = _merge_openapi_tool_request_headers(headers)
        if auth_type is not None:
            from litellm.proxy.mcp_server.outbound_credentials.adapter import (
                raise_public,
                validate_static_credential,
            )
            from litellm.proxy.mcp_server.outbound_credentials.result import Error, Ok

            match validate_static_credential(auth_type, effective_headers, upstream_token_header, headers or ()):
                case Error(error):
                    raise_public(error)
                case Ok():
                    pass

        # Build URL from base_url and path
        url = base_url + path

        # Replace path parameters using original names from OpenAPI spec
        # Apply path traversal validation and URL encoding
        for param_name in path_params:
            param_value = kwargs.get(param_name)
            if _is_empty_argument(param_value):
                if "{" + param_name + "}" in path:
                    return TextResult("Missing path parameter: " + param_name)
            else:
                try:
                    # Sanitize and encode path parameter to prevent traversal attacks
                    safe_value = _sanitize_path_parameter_value(param_value, param_name)
                except ValueError as exc:
                    return TextResult("Invalid path parameter: " + str(exc))
                # Replace {param_name} or {{param_name}} in URL
                url = url.replace("{" + param_name + "}", safe_value)
                url = url.replace("{{" + param_name + "}}", safe_value)

        # Build query params using original parameter names
        params: Final[dict[str, object]] = {}
        for param_name in query_params:
            param_value = kwargs.get(param_name)
            if not _is_empty_argument(param_value):
                # Use original parameter name in query string (as expected by API)
                params[param_name] = param_value

        json_body: Final = _json_body(kwargs, body_params, wraps_list_body)
        form_arguments: Final = {name: kwargs[name] for name in form_params if not _is_empty_argument(kwargs.get(name))}
        form_body: Final = (
            None
            if has_header(effective_headers, "Content-Type")
            else _form_fields(json_body if sends_form else form_arguments) or None
        )
        json_payload: Final = json_body if form_body is None else None
        has_body_argument: Final = any(kwargs.get(name) is not None for name in body_params)
        request_headers: Final = _with_header_arguments(effective_headers, header_params, kwargs)

        pins_checked_address: Final = await _check_tool_destination(url, configured_urls)
        client: Final = _upstream_client()
        upstream: Final = server_label or f"{original_method.upper()} {path}"
        url_token: Final = _request_upstream_url.set(url)
        pin_token: Final = _pin_tool_destination.set(pins_checked_address)
        hop_token: Final = _pinned_hop.set(None)

        try:
            if original_method == "get":
                response = await client.get(url, params=params, headers=request_headers)
            elif original_method == "post":
                response = await client.post(
                    url, params=params, json=json_payload, data=form_body, headers=request_headers
                )
            elif original_method == "put":
                response = await client.put(
                    url, params=params, json=json_payload, data=form_body, headers=request_headers
                )
            elif original_method == "delete":
                response = await client.delete(
                    url,
                    params=params,
                    json=json_payload if has_body_argument else None,
                    data=form_body,
                    headers=request_headers,
                )
            elif original_method == "patch":
                response = await client.patch(
                    url, params=params, json=json_payload, data=form_body, headers=request_headers
                )
            else:
                return TextResult(f"Unsupported HTTP method: {original_method}")
        except MaskedHTTPStatusError as e:
            _raise_for_upstream_failure(
                e.response, upstream, relays_upstream_auth, has_header(effective_headers, "Authorization")
            )
            raise
        finally:
            _request_upstream_url.reset(url_token)
            _pin_tool_destination.reset(pin_token)
            _pinned_hop.reset(hop_token)

        _raise_for_upstream_failure(
            response, upstream, relays_upstream_auth, has_header(effective_headers, "Authorization")
        )
        return parse_http_body(response.text)

    return tool_function


def register_tools_from_openapi(spec: _OpenAPISpec, base_url: str) -> None:
    """Register MCP tools from OpenAPI specification."""
    paths: Final = spec.get("paths", {})
    used_names: Final[set[str]] = set()

    for path, path_item in paths.items():
        for method in ("get", "post", "put", "delete", "patch"):
            if method in path_item:
                operation = path_item[method]

                # Generate tool name. Sanitize to ^[a-zA-Z0-9_-]+$ (lowercase)
                # so the resulting name is valid across OpenAI/Anthropic/Bedrock.
                # Many specs (e.g. GitHub REST) use tag-namespaced operationIds
                # like "actions/download-job-logs-for-workflow-run" which
                # contain '/' and would 400 at the LLM provider boundary.
                operation_id = operation.get("operationId", f"{method}_{path}")
                tool_name = sanitize_openapi_tool_name(operation_id)

                # Disambiguate collisions: two operationIds that differ only
                # by sanitized characters (e.g. "foo/list" and "foo.list")
                # would both become "foo_list". Append _2, _3, … to keep
                # every tool reachable, mirroring the Anthropic-side logic
                # in build_anthropic_tool_name_maps.
                unique = tool_name
                n = 1
                while unique in used_names:
                    n += 1
                    suffix = f"_{n}"
                    unique = tool_name[: OPENAPI_TOOL_NAME_MAX_LEN - len(suffix)] + suffix
                tool_name = unique
                used_names.add(tool_name)

                # Get description
                description = operation.get("summary", operation.get("description", f"{method.upper()} {path}"))

                # Build input schema
                input_schema = build_input_schema(operation)

                # Create tool function
                tool_func = create_tool_function(path, method, operation, base_url, configured_urls=(base_url,))
                tool_func.__name__ = tool_name
                tool_func.__doc__ = description

                # Register tool with local registry
                global_mcp_tool_registry.register_tool(
                    name=tool_name,
                    description=description,
                    input_schema=input_schema,
                    handler=tool_func,
                )
                verbose_logger.debug("Registered tool: %s", tool_name)
