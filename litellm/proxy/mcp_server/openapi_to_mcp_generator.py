"""
This module is used to generate MCP tools from OpenAPI specs.
"""

import asyncio
import contextvars
import json
import math
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import PurePosixPath
from typing import (
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    Protocol,
    TypeAlias,
    TypedDict,
    cast,  # noqa: TID251  # existing OpenAPI Protocol fields have no runtime schema
    overload,
)
from urllib.parse import quote

import httpx
import yaml
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, Required
from yaml.events import AliasEvent, ScalarEvent
from yaml.nodes import MappingNode, Node, ScalarNode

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
from litellm.litellm_core_utils.url_utils import async_safe_get
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    header_value,
    httpxSpecialProvider,
)
from litellm.proxy.mcp_server.tool_outcome import JsonResult, TextResult, parse_http_body
from litellm.proxy.mcp_server.tool_registry import (
    global_mcp_tool_registry,
)
from litellm.types.mcp import MCPAuthType, credential_redirect_hook, custom_credential_slot


class _OpenAPIJSONSchema(TypedDict, total=False):
    properties: Mapping[str, "_OpenAPIJSONSchema"]
    required: ReadOnly[Sequence[str]]
    type: ReadOnly[str]
    description: ReadOnly[str]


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
    schemas: ReadOnly[Mapping[str, _OpenAPIJSONSchema]]
    requestBodies: ReadOnly[Mapping[str, _OpenAPIRequestBody]]


class _OpenAPIServer(TypedDict):
    url: ReadOnly[str]


class _OpenAPISpec(TypedDict, total=False):
    paths: ReadOnly[Mapping[str, _OpenAPIPathItem]]
    components: ReadOnly[_OpenAPIComponents]
    definitions: ReadOnly[Mapping[str, _OpenAPIJSONSchema]]
    servers: ReadOnly[Sequence[_OpenAPIServer]]
    host: ReadOnly[str]
    schemes: ReadOnly[Sequence[str]]
    basePath: ReadOnly[str]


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


def _lookup_schema_ref(
    ref: str,
    component_schemas: Mapping[str, _OpenAPIJSONSchema],
    definitions: Mapping[str, _OpenAPIJSONSchema],
) -> _OpenAPIJSONSchema | None:
    if ref.startswith("#/components/schemas/"):
        return component_schemas.get(ref.split("/")[-1])
    if ref.startswith("#/definitions/"):
        return definitions.get(ref.split("/")[-1])
    return None


def _resolve_schema_ref(
    schema: _OpenAPIJSONSchema,
    component_schemas: Mapping[str, _OpenAPIJSONSchema],
    definitions: Mapping[str, _OpenAPIJSONSchema],
    seen: frozenset[str] = frozenset(),
) -> _OpenAPIJSONSchema:
    ref: Final = schema.get("$ref", "")
    target: Final = (
        _lookup_schema_ref(ref, component_schemas, definitions)
        if isinstance(ref, str) and ref and ref not in seen
        else None
    )
    next_seen: Final = seen | {ref} if target is not None and isinstance(ref, str) else seen
    resolved: Final[_OpenAPIJSONSchema] = (
        _resolve_schema_ref(target, component_schemas, definitions, next_seen) if target is not None else schema
    )

    raw_props: Final = resolved.get("properties")
    if isinstance(raw_props, Mapping) and raw_props:
        resolved_props: Final = {
            prop_name: _resolve_property_schema_ref(prop_schema, component_schemas, definitions, next_seen)
            for prop_name, prop_schema in raw_props.items()
        }
        return {**resolved, "properties": resolved_props}
    return resolved


def _resolve_property_schema_ref(
    prop_schema: _OpenAPIJSONSchema,
    component_schemas: Mapping[str, _OpenAPIJSONSchema],
    definitions: Mapping[str, _OpenAPIJSONSchema],
    seen: frozenset[str],
) -> _OpenAPIJSONSchema:
    prop_ref: Final = prop_schema.get("$ref")
    if not isinstance(prop_ref, str) or not prop_ref or prop_ref in seen:
        return prop_schema
    target: Final = _lookup_schema_ref(prop_ref, component_schemas, definitions)
    if target is None:
        return prop_schema
    return _resolve_schema_ref(target, component_schemas, definitions, seen | {prop_ref})


def _resolve_request_body(
    request_body: _OpenAPIRequestBody,
    components: _OpenAPIComponents,
    definitions: Mapping[str, _OpenAPIJSONSchema],
) -> _OpenAPIRequestBody:
    component_bodies: Final = components.get("requestBodies", {})
    ref: Final = request_body.get("$ref", "")
    target: Final = (
        component_bodies.get(ref.split("/")[-1])
        if isinstance(ref, str) and ref.startswith("#/components/requestBodies/")
        else None
    )
    resolved_body: Final[_OpenAPIRequestBody] = target if target is not None else request_body

    content: Final = resolved_body.get("content")
    if not isinstance(content, Mapping):
        return resolved_body

    component_schemas: Final = components.get("schemas", {})
    updated_content: Final[Mapping[str, _OpenAPIMediaType]] = {
        media_type_name: (
            {**media_type, "schema": _resolve_schema_ref(media_type["schema"], component_schemas, definitions)}
            if media_type_name.lower().split(";")[0].strip() == "application/json" and "schema" in media_type
            else media_type
        )
        for media_type_name, media_type in content.items()
    }
    return {**resolved_body, "content": updated_content}


def _with_resolved_param_schema(
    param: _OpenAPIParameter,
    component_schemas: Mapping[str, _OpenAPIJSONSchema],
    definitions: Mapping[str, _OpenAPIJSONSchema],
) -> _OpenAPIParameter:
    if param.get("in") == "body" and "schema" in param:
        return {**param, "schema": _resolve_schema_ref(param["schema"], component_schemas, definitions)}
    return param


def resolve_operation_params(
    operation: _OpenAPIOperation,
    path_item: _OpenAPIPathItem,
    components: _OpenAPIComponents,
    definitions: Mapping[str, _OpenAPIJSONSchema] | None = None,
) -> _OpenAPIOperation:
    """Return a copy of *operation* with fully-resolved, merged parameters and requestBody."""
    component_params: Final[Mapping[str, _OpenAPIParameter]] = components.get("parameters", {})
    component_schemas: Final[Mapping[str, _OpenAPIJSONSchema]] = components.get("schemas", {})
    spec_definitions: Final[Mapping[str, _OpenAPIJSONSchema]] = definitions or {}
    path_level: Final = _resolve_param_list(path_item.get("parameters", []), component_params)
    op_level: Final = _resolve_param_list(operation.get("parameters", []), component_params)
    op_keys: Final = {(p["name"], p.get("in")) for p in op_level}
    merged_raw: Final = [p for p in path_level if (p["name"], p.get("in")) not in op_keys] + op_level
    merged: Final[tuple[_OpenAPIParameter, ...]] = tuple(
        _with_resolved_param_schema(param, component_schemas, spec_definitions) for param in merged_raw
    )
    if "requestBody" in operation:
        resolved_rb: Final = _resolve_request_body(operation["requestBody"], components, spec_definitions)
        return {**operation, "parameters": merged, "requestBody": resolved_rb}
    return {**operation, "parameters": merged}


class _FlattenedBodySpec(NamedTuple):
    wrapper_name: str
    description: str
    required: bool
    schema: _OpenAPIJSONSchema
    flat_properties: Mapping[str, _OpenAPIJSONSchema]
    flat_required: tuple[str, ...]


def _find_raw_body_source(
    operation: _OpenAPIOperation,
) -> tuple[str, str, bool, _OpenAPIJSONSchema] | None:
    if "requestBody" in operation:
        request_body: Final[_OpenAPIRequestBody] = operation["requestBody"]
        content: Final[Mapping[str, _OpenAPIMediaType]] = request_body.get("content", {})
        json_media: Final = content.get("application/json") or next(
            (
                media_val
                for media_key, media_val in content.items()
                if media_key.lower().split(";")[0].strip() == "application/json"
            ),
            None,
        )
        if json_media is not None:
            return (
                "body",
                request_body.get("description", "Request body"),
                bool(request_body.get("required", False)),
                json_media.get("schema", {}),
            )

    for param in operation.get("parameters", ()):
        if "name" in param and param.get("in") == "body":
            return (
                param["name"],
                param.get("description", "Request body"),
                bool(param.get("required", False)),
                param.get("schema", {}),
            )
    return None


def _extract_body_spec(operation: _OpenAPIOperation) -> _FlattenedBodySpec | None:
    raw_source: Final = _find_raw_body_source(operation)
    if raw_source is None:
        return None
    wrapper_name, description, body_required, schema = raw_source

    non_body_names: Final = {
        param["name"] for param in operation.get("parameters", ()) if "name" in param and param.get("in") != "body"
    }
    raw_props: Final = schema.get("properties")
    schema_type: Final = schema.get("type")
    should_flatten: Final = (
        isinstance(raw_props, Mapping)
        and len(raw_props) > 0
        and (schema_type is None or schema_type == "object")
        and not any(prop_name in non_body_names for prop_name in raw_props)
    )
    flat_properties: Final[Mapping[str, _OpenAPIJSONSchema]] = (
        dict(raw_props) if should_flatten and isinstance(raw_props, Mapping) else {}
    )
    raw_req: Final = schema.get("required", ())
    flat_required: Final[tuple[str, ...]] = (
        tuple(r for r in raw_req if r in flat_properties) if should_flatten and body_required else ()
    )

    return _FlattenedBodySpec(
        wrapper_name=wrapper_name,
        description=description,
        required=body_required,
        schema=schema,
        flat_properties=flat_properties,
        flat_required=flat_required,
    )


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


def build_input_schema(operation: _OpenAPIOperation) -> dict[str, object]:
    """Build MCP input schema from OpenAPI operation."""
    properties: Final = {}
    required: Final[list[str]] = []

    if "parameters" in operation:
        for param in operation["parameters"]:
            if "name" not in param or param.get("in") == "body":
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

    body_spec: Final = _extract_body_spec(operation)
    if body_spec is not None:
        if body_spec.flat_properties:
            for prop_name, prop_schema in body_spec.flat_properties.items():
                properties[prop_name] = prop_schema
            for req_name in body_spec.flat_required:
                if req_name not in required:
                    required.append(req_name)
        else:
            wrapper_type: Final = body_spec.schema.get("type", "object")
            wrapper_schema: Final = {
                "type": wrapper_type,
                "description": body_spec.description,
                **(
                    {"properties": body_spec.schema["properties"]}
                    if "properties" in body_spec.schema
                    else ({"properties": {}} if wrapper_type == "object" else {})
                ),
                **({"required": list(body_spec.schema["required"])} if "required" in body_spec.schema else {}),
            }
            properties[body_spec.wrapper_name] = wrapper_schema
            if body_spec.required:
                required.append(body_spec.wrapper_name)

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


def _upstream_client() -> AsyncHTTPHandler:
    """The HTTP client for one upstream call, guarded when a credential rides a custom slot.

    A resolved credential outside ``Authorization`` is not stripped across origins by the client
    itself, so this arm installs the same hook the MCP client uses. Both variants come from the
    shared cache, so a guarded call reuses its connection pool like any other.
    """
    if custom_credential_slot(request_resolved_auth_headers.get()) is None:
        return get_async_httpx_client(llm_provider=httpxSpecialProvider.MCP)
    return get_async_httpx_client(
        llm_provider=httpxSpecialProvider.MCP,
        params={"event_hooks": {"request": [_drop_credential_across_origin]}},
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
        )
    raise MCPOpenApiUpstreamError(response.status_code, upstream)


def _as_json_dict(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, dict):
        return None
    try:
        return _OPENAPI_DOCUMENT.validate_python(value)
    except ValidationError:
        return None


def _build_json_body(
    kwargs: Mapping[str, object],
    body_params: Sequence[str],
    flat_body_props: Mapping[str, _OpenAPIJSONSchema],
    body_prop_is_object: bool,
) -> Mapping[str, object] | None:
    if not body_params:
        return None
    other_flat_keys: Final = {k for k in flat_body_props if k != "body" and k in kwargs}
    raw_body: Final = kwargs.get("body")
    raw_body_dict: Final = _as_json_dict(raw_body)
    is_legacy_body_wrapper: Final = "body" in kwargs and (
        "body" not in flat_body_props or (raw_body_dict is not None and not body_prop_is_object and not other_flat_keys)
    )
    flat_payload: Final[Mapping[str, object]] = {
        k: kwargs[k] for k in flat_body_props if k in kwargs and not (k == "body" and is_legacy_body_wrapper)
    }
    if flat_payload:
        if is_legacy_body_wrapper and raw_body_dict is not None:
            return {**raw_body_dict, **flat_payload}
        return flat_payload

    body_value: Final[object] = raw_body or next(
        (kwargs[param_name] for param_name in body_params if kwargs.get(param_name)),
        None,
    )
    body_dict: Final = _as_json_dict(body_value)
    if body_dict is not None:
        return body_dict
    if body_value:
        try:
            parsed: Final[object] = json.loads(body_value) if isinstance(body_value, str) else {"data": body_value}
        except (json.JSONDecodeError, TypeError):
            return {"data": body_value}
        else:
            parsed_dict: Final = _as_json_dict(parsed)
            return parsed_dict if parsed_dict is not None else {"data": parsed}
    return None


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
    body_spec: Final = _extract_body_spec(operation)
    flat_body_props: Final[Mapping[str, _OpenAPIJSONSchema]] = (
        body_spec.flat_properties if body_spec is not None else {}
    )
    flat_body_prop_schema: Final = flat_body_props.get("body")
    body_prop_is_object: Final = flat_body_prop_schema is not None and flat_body_prop_schema.get("type") == "object"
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
            param_value = kwargs.get(param_name, "")
            if param_value:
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
            param_value = kwargs.get(param_name, "")
            if param_value:
                # Use original parameter name in query string (as expected by API)
                params[param_name] = param_value

        # Build request body
        json_body: Final = _build_json_body(kwargs, body_params, flat_body_props, body_prop_is_object)

        client: Final = _upstream_client()
        upstream: Final = server_label or f"{original_method.upper()} {path}"
        url_token: Final = _request_upstream_url.set(url)

        try:
            if original_method == "get":
                response = await client.get(url, params=params, headers=effective_headers)
            elif original_method == "post":
                response = await client.post(url, params=params, json=json_body, headers=effective_headers)
            elif original_method == "put":
                response = await client.put(url, params=params, json=json_body, headers=effective_headers)
            elif original_method == "delete":
                response = await client.delete(url, params=params, headers=effective_headers)
            elif original_method == "patch":
                response = await client.patch(url, params=params, json=json_body, headers=effective_headers)
            else:
                return TextResult(f"Unsupported HTTP method: {original_method}")
        except MaskedHTTPStatusError as e:
            _raise_for_upstream_failure(e.response, upstream, relays_upstream_auth)
            raise
        finally:
            _request_upstream_url.reset(url_token)

        _raise_for_upstream_failure(response, upstream, relays_upstream_auth)
        return parse_http_body(response.text)

    return tool_function


def register_tools_from_openapi(spec: _OpenAPISpec, base_url: str) -> None:
    """Register MCP tools from OpenAPI specification."""
    paths: Final = spec.get("paths", {})
    components: Final = spec.get("components", {})
    definitions: Final = spec.get("definitions", {})
    used_names: Final[set[str]] = set()

    for path, path_item in paths.items():
        for method in ("get", "post", "put", "delete", "patch"):
            if method in path_item:
                operation = resolve_operation_params(path_item[method], path_item, components, definitions)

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
                tool_func = create_tool_function(path, method, operation, base_url)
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
