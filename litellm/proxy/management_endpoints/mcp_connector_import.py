"""
Convert Anthropic MCP connector definitions into LiteLLM MCP server create requests.

Two interchange shapes are accepted:
- the ``mcpServers`` mapping used by Claude Desktop / Claude Code config files
- the ``mcp_servers`` array used by the Anthropic Messages API MCP connector
"""

import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Final

from pydantic import AliasChoices, ConfigDict, Field, JsonValue, ValidationError, field_validator
from pydantic.json_schema import SkipJsonSchema

from litellm.proxy._types import MCPApprovalStatus, NewMCPServerRequest
from litellm.proxy.mcp_server.mcp_catalog import CatalogPreset, mcp_url_key, one_click_refusal
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.mcp import MCPAuth, MCPAuthType, MCPCredentials, MCPTransport


class MCPConnectorEntry(LiteLLMBaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name: str | None = None
    type: str | None = None
    url: str | None = None
    authorization_token: str | None = Field(
        default=None, validation_alias=AliasChoices("authorization_token", "authorizationToken")
    )
    headers: Mapping[str, str] | None = None
    command: str | None = None
    args: tuple[str, ...] = Field(default_factory=tuple)
    env: Mapping[str, str] = Field(default_factory=dict)
    description: str | None = None
    # Read only to refuse it: an import that dropped accounts would look like it kept them.
    auth_profiles: SkipJsonSchema[JsonValue] = Field(default=None, exclude=True, repr=False)


class MCPConnectorImportRequest(LiteLLMBaseModel):
    model_config = ConfigDict(populate_by_name=True)

    mcp_servers: Mapping[str, MCPConnectorEntry] | tuple[MCPConnectorEntry, ...] = Field(
        validation_alias=AliasChoices("mcp_servers", "mcpServers")
    )


class MCPCatalogInstallRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    servers: tuple[str, ...] = Field(min_length=1, max_length=200)
    access_groups: tuple[str, ...] = ()
    allow_all_keys: bool = False

    @field_validator("access_groups")
    @classmethod
    def _each_name_once(cls, groups: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for group in groups if (name := group.strip())))


@dataclass(frozen=True, slots=True)
class ConvertedConnector:
    name: str
    request: NewMCPServerRequest


@dataclass(frozen=True, slots=True)
class ConnectorConversionError:
    name: str
    error: str


class MCPConnectorImportResult(LiteLLMBaseModel):
    name: str
    server_id: str
    alias: str


class MCPConnectorImportSkipped(LiteLLMBaseModel):
    name: str
    reason: str


class MCPConnectorImportFailure(LiteLLMBaseModel):
    name: str
    error: str


class MCPConnectorImportResponse(LiteLLMBaseModel):
    imported: tuple[MCPConnectorImportResult, ...]
    skipped: tuple[MCPConnectorImportSkipped, ...]
    errors: tuple[MCPConnectorImportFailure, ...]


class MCPCatalogInstallResponse(MCPConnectorImportResponse):
    model_config = ConfigDict(frozen=True)

    unregistered: tuple[MCPConnectorImportFailure, ...]


_INVALID_SERVER_NAME_CHARS: Final = re.compile(r"[^A-Za-z0-9_]")


def sanitize_connector_name(name: str) -> str:
    sanitized: Final = re.sub(r"_+", "_", _INVALID_SERVER_NAME_CHARS.sub("_", name.strip())).strip("_")
    return sanitized


_SSE_TYPES: Final = frozenset({"sse"})
_URL_TYPES: Final = frozenset({"url", "http", "streamable_http", "streamable-http", "sse", ""})


def _convert_entry(name: str, entry: MCPConnectorEntry) -> ConvertedConnector | ConnectorConversionError:
    sanitized_name: Final = sanitize_connector_name(name)
    if not sanitized_name:
        return ConnectorConversionError(name=name, error="Connector name is empty after sanitization.")

    if entry.url and entry.command:
        return ConnectorConversionError(name=name, error="Connector cannot have both a url and a command.")

    if entry.command:
        try:
            stdio_request: Final = NewMCPServerRequest(
                server_name=sanitized_name,
                alias=sanitized_name,
                description=entry.description,
                approval_status=MCPApprovalStatus.active,
                transport=MCPTransport.stdio,
                command=entry.command,
                args=list(entry.args),
                env=dict(entry.env),
            )
        except ValidationError as e:
            return ConnectorConversionError(name=name, error=_first_validation_message(e))
        return ConvertedConnector(name=name, request=stdio_request)

    if not entry.url:
        return ConnectorConversionError(name=name, error="Connector must have either a url or a command.")

    entry_type: Final = (entry.type or "").lower()
    if entry_type not in _URL_TYPES:
        return ConnectorConversionError(name=name, error=f"Unsupported connector type '{entry.type}'.")

    transport: Final = MCPTransport.sse if entry_type in _SSE_TYPES else MCPTransport.http
    auth: Final = _remote_auth(entry)
    try:
        remote_request: Final = NewMCPServerRequest(
            server_name=sanitized_name,
            alias=sanitized_name,
            description=entry.description,
            approval_status=MCPApprovalStatus.active,
            transport=transport,
            url=entry.url,
            auth_type=auth.auth_type,
            credentials=auth.credentials,
            static_headers=auth.static_headers,
        )
    except ValidationError as e:
        return ConnectorConversionError(name=name, error=_first_validation_message(e))
    return ConvertedConnector(name=name, request=remote_request)


@dataclass(frozen=True, slots=True)
class _RemoteAuth:
    auth_type: MCPAuthType
    credentials: MCPCredentials | None
    static_headers: dict[str, str] | None


_AUTHORIZATION_HEADER: Final = "authorization"
_BEARER_PREFIX: Final = "bearer "


def _remote_auth(entry: MCPConnectorEntry) -> _RemoteAuth:
    headers: Final[Mapping[str, str]] = entry.headers or {}
    header_value: Final = next((value for key, value in headers.items() if key.lower() == _AUTHORIZATION_HEADER), None)
    remaining: Final = {key: value for key, value in headers.items() if key.lower() != _AUTHORIZATION_HEADER} or None
    if entry.authorization_token:
        return _RemoteAuth(MCPAuth.bearer_token, {"auth_value": entry.authorization_token}, remaining)
    if not header_value:
        return _RemoteAuth(MCPAuth.none, None, remaining)
    if header_value.lower().startswith(_BEARER_PREFIX):
        return _RemoteAuth(MCPAuth.bearer_token, {"auth_value": header_value[len(_BEARER_PREFIX) :]}, remaining)
    return _RemoteAuth(MCPAuth.authorization, {"auth_value": header_value}, remaining)


def _first_validation_message(error: ValidationError) -> str:
    messages: Final = tuple(str(detail.get("msg", "")) for detail in error.errors())
    return messages[0] if messages else str(error)


def convert_connector_entries(
    payload: MCPConnectorImportRequest,
) -> tuple[ConvertedConnector | ConnectorConversionError, ...]:
    servers: Final = payload.mcp_servers
    if isinstance(servers, Mapping):
        return tuple(_convert_entry(name, entry) for name, entry in servers.items())
    return tuple(
        _convert_entry(entry.name or "", entry) if entry.name else _named_entry_error(index, entry)
        for index, entry in enumerate(servers)
    )


def _named_entry_error(index: int, entry: MCPConnectorEntry) -> ConnectorConversionError:
    return ConnectorConversionError(
        name=entry.url or f"entry {index}",
        error="Connector entries in list form must have a name.",
    )


def convert_catalog_entries(
    payload: MCPCatalogInstallRequest,
    catalog: Sequence[CatalogPreset],
    server_by_url: Mapping[str | None, str],
    submitted_names: Set[str],
) -> tuple[ConvertedConnector | ConnectorConversionError | MCPConnectorImportSkipped, ...]:
    presets: Final = {preset["name"]: preset for preset in catalog}
    return tuple(
        _convert_preset(name, presets.get(name), payload, server_by_url, submitted_names) for name in payload.servers
    )


def _convert_preset(
    name: str,
    preset: CatalogPreset | None,
    payload: MCPCatalogInstallRequest,
    server_by_url: Mapping[str | None, str],
    submitted_names: Set[str],
) -> ConvertedConnector | ConnectorConversionError | MCPConnectorImportSkipped:
    if preset is None:
        return ConnectorConversionError(name=name, error="Not in the MCP server catalog.")
    refusal: Final = one_click_refusal(preset)
    if refusal is not None:
        return ConnectorConversionError(name=name, error=refusal)
    url: Final = preset.get("url")
    existing: Final = server_by_url.get(mcp_url_key(url))
    if existing is not None:
        return MCPConnectorImportSkipped(name=name, reason=f"The MCP server '{existing}' already uses {url}.")
    alias: Final = sanitize_connector_name(name)
    if alias.lower() in submitted_names:
        return ConnectorConversionError(
            name=name,
            error=f"A server under Submitted MCPs already uses the name '{alias}'. Approve or delete that one first.",
        )
    auth_type: Final = preset.get("auth_type")
    oauth_client: Final = preset.get("oauth_client")
    scopes: Final = oauth_client["scopes"] if oauth_client else ()
    auth_method: Final = oauth_client.get("token_endpoint_auth_method") if oauth_client else None
    scoped: Final[MCPCredentials] = {"scopes": list(scopes)} if scopes else {}
    authenticated: Final[MCPCredentials] = {"token_endpoint_auth_method": auth_method} if auth_method else {}
    resource: Final = preset.get("upstream_resource")
    indicated: Final[MCPCredentials] = {"upstream_resource": resource} if resource else {}
    credentials: Final[MCPCredentials] = {**scoped, **authenticated, **indicated}
    return ConvertedConnector(
        name=name,
        request=NewMCPServerRequest(
            server_name=alias,
            alias=alias,
            description=preset["description"],
            transport=MCPTransport.http,
            url=url,
            auth_type=auth_type,
            oauth2_flow="authorization_code" if auth_type == MCPAuth.oauth2 else None,
            credentials=credentials or None,
            mcp_info={
                "server_name": alias,
                "display_name": preset["title"],
                "description": preset["description"],
                "logo_url": preset.get("icon_url"),
            },
            mcp_access_groups=list(payload.access_groups),
            allow_all_keys=payload.allow_all_keys,
            approval_status=MCPApprovalStatus.active,
        ),
    )
